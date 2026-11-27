"""Multi-task XGBoost: each auxiliary trait in turn is the target (predicted from the other traits), then transferred to T1D.
Rows = (SNP, target trait). Features = |Z| of the auxiliary traits and their max |Z| within +-250 kb (the target's own columns masked as NaN)
      + rg and cross-trait LDSC intercept between the target and each input trait (trait encoding / sample overlap)
      + rg-weighted aggregates + MAF, L2. The T1D Z is never a feature.
Settings (all leave-one-chromosome-out, with every task split on the same chromosomes):
  ST single-task (T1D labels only) | ZS zero-shot (auxiliary labels only) | MT multi-task (auxiliary + T1D) | FT ZS pre-training then T1D fine-tuning
Label: P < 1e-4 for the trait (|Z| > 3.719).
"""
import json
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score

R = "."
import os
AUX = os.environ.get("MT_AUX", "HT_2026,HT_Sakaue,RA,SLE,CEL,VIT,IBD,PSO,MS,ACNE,PSC,SSC,PBC").split(",")
TAG = os.environ.get("MT_TAG", "")                       # output file suffix
K = int(os.environ.get("MT_FOLDS", "22"))               # 22 = leave one chromosome out; < 22 = chromosome-group folds (fast ablations)
SETTINGS = os.environ.get("MT_SETTINGS", "ST,ZS,MT,FT").split(",")
NROUND = int(os.environ.get("MT_NROUND", "400"))
fold_of = {c: (c - 1) % K for c in range(1, 23)}
ZT = 3.719
d = pd.read_csv(f"{R}/work/model/features_hm3.tsv.gz", sep="\t")
rg = pd.read_csv(f"{R}/results/ldsc/rg_matrix.tsv", sep="\t", index_col=0)
it = pd.read_csv(f"{R}/results/ldsc/intercept_matrix.tsv", sep="\t", index_col=0)
A = np.abs(d[[f"Z_{t}" for t in AUX]].to_numpy()); Wn = d[[f"W_{t}" for t in AUX]].to_numpy()
base = d[["MAF", "L2"]].to_numpy()
## Extra per-SNP functional features (trait-independent or estimated leave-one-chromosome-out): MT_EXTRA="file1:column_prefix,file2:column_prefix", merged by SNP, missing values kept as NaN
EXTRA = []
for spec in filter(None, os.environ.get("MT_EXTRA", "").split(",")):
    f, pre = spec.split(":"); e = pd.read_csv(f, sep="	") if not f.endswith(".parquet") else pd.read_parquet(f)
    cols = [c for c in e.columns if c != "SNP" and c.startswith(pre)]
    base = np.column_stack([base, d[["SNP"]].merge(e[["SNP"] + cols], on="SNP", how="left")[cols].to_numpy(np.float32)])
    EXTRA += cols
print("extra features:", len(EXTRA), EXTRA[:6], flush=True)
## AlphaGenome selection-leakage fix: AlphaGenome scored only SNPs with |Z| > 3 in some auxiliary trait or in the random background.
## With trait t as the target, AG features are kept only for SNPs that would have been selected without t, so AG availability does not depend on the target's own Z.
AG_POS = [2 + k for k, c in enumerate(EXTRA) if c.startswith("AG_")]
if AG_POS:
    SEL = ["HT_2026", "HT_Sakaue", "RA", "SLE", "CEL", "VIT", "IBD", "PSO", "MS", "PSC", "SSC", "PBC", "JIA", "GRAVES"]
    rnd = d.SNP.isin(pd.read_csv(f"{R}/work/alphagenome/bulk/selected_snps.tsv", sep="	").query("set == 'random'").SNP).to_numpy()
    zs = np.abs(d[[f"Z_{t}" for t in SEL]].to_numpy()); zs = np.nan_to_num(zs, nan=0.0)
    o = np.argsort(-zs, 1); top1 = np.take_along_axis(zs, o[:, :1], 1)[:, 0]; top2 = np.take_along_axis(zs, o[:, 1:2], 1)[:, 0]
    AG_AVAIL = {t: rnd | (np.where(o[:, 0] == k, top2, top1) > 3) for k, t in enumerate(SEL)}
    print("AG leakage fix: masking per target", len(AG_POS), "columns", flush=True)
FEAT = [f"A_{t}" for t in AUX] + [f"W_{t}" for t in AUX] + [f"rg_{t}" for t in AUX] + [f"int_{t}" for t in AUX] \
       + ["RGW_A", "RGW_W", "MAX_A", "MAX_W", "MAF", "L2"] + EXTRA

def mx(x, ar):
    """Maximum only over input traits with |rg| >= 0.1 with the target, so large unrelated traits do not dominate."""
    k = ar >= 0.1
    return np.nanmax(np.where(k, x, np.nan), 1) if k.any() else np.full(len(x), np.nan)

def block(target, idx):
    """Feature matrix for target trait `target` on rows idx."""
    a, w = A[idx].copy(), Wn[idx].copy()
    bb = base[idx].copy()
    if AG_POS and target in AG_AVAIL:
        bb[np.ix_(~AG_AVAIL[target][idx], AG_POS)] = np.nan
    r = np.array([np.nan if t == target else rg.loc[target, t] for t in AUX])
    c = np.array([np.nan if t == target else it.loc[target, t] for t in AUX])
    if target in AUX:
        j = AUX.index(target); a[:, j] = np.nan; w[:, j] = np.nan
    ar = np.abs(np.nan_to_num(r)); m = ~np.isnan(a)
    rgw_a = np.nansum(a * ar, 1) / np.maximum((m * ar).sum(1), 1e-9)
    rgw_w = np.nansum(w * ar, 1) / np.maximum((~np.isnan(w) * ar).sum(1), 1e-9)
    X = np.column_stack([a, w, np.tile(r, (len(idx), 1)), np.tile(c, (len(idx), 1)),
                         rgw_a, rgw_w, mx(a, ar), mx(w, ar), bb])
    return X.astype(np.float32)

rng = np.random.default_rng(2026)
def task_rows(target, neg_frac=0.05):
    z = d.T1D_Z.to_numpy() if target == "T1D" else d[f"Z_{target}"].to_numpy()
    ok = ~np.isnan(z); y = (np.abs(z) > ZT) & ok
    keep = y | (ok & (rng.random(len(d)) < neg_frac))
    idx = np.where(keep)[0]
    wt = np.where(y[idx], 1.0, 1.0 / neg_frac)
    return dict(X=block(target, idx), y=y[idx].astype(int), w=wt, chr=np.array([fold_of[c] for c in d.CHR.to_numpy()[idx]]))
TASKS = os.environ.get("MT_TASKS", ",".join(AUX)).split(",")   # traits used as training targets (default: all input traits)
tasks = {t: task_rows(t) for t in TASKS + ["T1D"]}
for t, v in tasks.items(): print(t, "positives:", v["y"].sum())
XT1D = block("T1D", np.arange(len(d)))
yT1D = (d.T1D_P < 1e-4).astype(int).to_numpy()

P = dict(max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=50,
         tree_method="hist", nthread=8, objective="binary:logistic", eval_metric="aucpr")
def fit(names, c, nround=NROUND, init=None):
    X = np.vstack([tasks[n]["X"][tasks[n]["chr"] != c] for n in names])
    y = np.concatenate([tasks[n]["y"][tasks[n]["chr"] != c] for n in names])
    w = np.concatenate([tasks[n]["w"][tasks[n]["chr"] != c] for n in names])
    # equal total positive weight per task so that traits with many loci do not dominate; negatives scaled accordingly
    tw = np.concatenate([np.full((tasks[n]["chr"] != c).sum(), 1.0 / max(tasks[n]["y"][tasks[n]["chr"] != c].sum(), 1)) for n in names])
    w = w * tw; w[y == 1] *= (w[y == 0].sum() / w[y == 1].sum())
    w = w / w.mean()          # rescale weights to mean 1, otherwise min_child_weight blocks every split
    dm = xgb.DMatrix(X, y, weight=w, feature_names=FEAT)
    return xgb.train(P, dm, nround, xgb_model=init)

oof = {k: np.zeros(len(d)) for k in SETTINGS}
imp_zs = []
fold_T1D = np.array([fold_of[c] for c in d.CHR.to_numpy()])
for c in range(K):
    te = fold_T1D == c; dte = xgb.DMatrix(XT1D[te], feature_names=FEAT)
    ms = {}
    if "ST" in SETTINGS: ms["ST"] = fit(["T1D"], c)
    if "ZS" in SETTINGS or "FT" in SETTINGS: ms["ZS"] = fit(TASKS, c)
    if "MT" in SETTINGS: ms["MT"] = fit(TASKS + ["T1D"], c)
    if "FT" in SETTINGS: ms["FT"] = fit(["T1D"], c, nround=NROUND // 2, init=ms["ZS"])
    for k in SETTINGS: oof[k][te] = ms[k].predict(dte)
    if "ZS" in ms: imp_zs.append(pd.Series(ms["ZS"].get_score(importance_type="gain")))
    print("fold", c, "done", flush=True)

out = d[["SNP", "CHR", "BP", "POS38", "T1D_Z", "T1D_P", "MVP_Z", "MVP_P"]].copy()
summ = {}
for k, p in oof.items():
    out[f"w_{k}"] = p / p.mean()
    summ[k] = dict(AUC=round(roc_auc_score(yT1D, p), 4), AUPRC=round(average_precision_score(yT1D, p), 4),
                   AUC_GWS=round(roc_auc_score(d.T1D_P < 5e-8, p), 4))
print(json.dumps(summ, indent=1))
if imp_zs: print("\nZero-shot feature importance (gain):\n", pd.concat(imp_zs, axis=1).mean(1).sort_values(ascending=False).round(1).head(20).to_string())
if imp_zs: pd.concat(imp_zs, axis=1).mean(1).sort_values(ascending=False).rename("gain").to_csv(f"{R}/results/model/importance_ZS{TAG}.tsv", sep="	")
out.to_csv(f"{R}/work/model/xgb_multitask_oof{TAG}.tsv.gz", sep="\t", index=False)
json.dump(summ, open(f"{R}/results/model/xgb_multitask_auc{TAG}.json", "w"), indent=1)
