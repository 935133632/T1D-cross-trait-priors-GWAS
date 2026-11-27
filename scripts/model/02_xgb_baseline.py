"""XGBoost baseline: auxiliary traits -> T1D prior; leave-one-chromosome-out; weighted P for new loci; MVP EUR validation.
Weighted P (Genovese, Roeder & Wasserman 2006): p_w = p / w with mean(w) = 1, so the FWER stays controlled;
w comes only from models trained on other chromosomes (out of fold) and never uses T1D data from the same chromosome.
"""
import sys, json
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import binomtest

R = "."
d = pd.read_csv(f"{R}/work/model/features_hm3.tsv.gz", sep="\t")
TR = ["HT_2026", "HT_Sakaue", "RA", "SLE", "CEL", "VIT", "IBD", "PSO", "MS", "ACNE"]
for t in TR: d[f"A_{t}"] = d[f"Z_{t}"].abs()
d["y"] = (d.T1D_P < 1e-4).astype(int)
print("SNPs", len(d), "| positives (T1D P<1e-4):", d.y.sum(), "| GWS:", (d.T1D_P < 5e-8).sum())

SETS = {
    "full":      [f"A_{t}" for t in TR] + [f"W_{t}" for t in TR] + ["MAF", "L2"],
    "acne_only": ["A_ACNE", "W_ACNE", "MAF", "L2"],      # negative control
    "maf_l2":    ["MAF", "L2"],
}
P = dict(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
         min_child_weight=50, tree_method="hist", n_jobs=8, eval_metric="aucpr")

def loco(cols):
    oof, imp = np.zeros(len(d)), []
    for c in range(1, 23):
        tr, te = d.CHR != c, d.CHR == c
        m = xgb.XGBClassifier(**P, scale_pos_weight=(1 - d.y[tr].mean()) / d.y[tr].mean())
        m.fit(d.loc[tr, cols], d.y[tr])
        oof[te.values] = m.predict_proba(d.loc[te, cols])[:, 1]
        imp.append(pd.Series(m.get_booster().get_score(importance_type="gain")))
    return oof, pd.concat(imp, axis=1).mean(axis=1).sort_values(ascending=False)

# McGrail GWS loci (including non-HapMap3 leads); +-1 Mb counts as known
lead = pd.read_csv(f"{R}/results/compare/EUR_GWAS.lead_loci.tsv", sep="\t")
known = d.T1D_P < 5e-8
for c, p in zip(lead.CHR, lead.POS):
    known |= (d.CHR == c) & ((d.POS38 - p).abs() < 1e6)

def clump(x, pcol, win=1e6):
    x = x.sort_values(pcol); keep = []
    for i, r in x.iterrows():
        if not any((k[0] == r.CHR) and abs(k[1] - r.BP) < win for k in keep):
            keep.append((r.CHR, r.BP, i))
    return x.loc[[k[2] for k in keep]]

def rep(x):
    x = x[x.MVP_Z.notna()]
    if len(x) == 0: return dict(n=0)
    same = np.sign(x.MVP_Z) == np.sign(x.T1D_Z)
    p1 = same & (x.MVP_P < 0.05)          # same direction and P < 0.05 (one-sided expectation 0.025)
    return dict(n=len(x), sign_concord=round(same.mean(), 3), p_sign=binomtest(same.sum(), len(x), 0.5).pvalue,
                rep_p05=round(p1.mean(), 3), p_rep=binomtest(p1.sum(), len(x), 0.025).pvalue)

res, out = {}, d[["SNP", "CHR", "BP", "POS38", "A1", "A2", "T1D_Z", "T1D_P", "MVP_Z", "MVP_P"]].copy()
for name, cols in SETS.items():
    oof, imp = loco(cols)
    w = oof / oof.mean(); out[f"w_{name}"] = w
    pw = d.T1D_P / w
    new = d[(pw < 5e-8) & ~known].assign(PW=pw[(pw < 5e-8) & ~known])
    newc = clump(new, "PW") if len(new) else new
    lost = clump(d[known & (d.T1D_P < 5e-8) & (pw >= 5e-8)], "T1D_P") if name else None
    res[name] = dict(AUC=round(roc_auc_score(d.y, oof), 4), AUPRC=round(average_precision_score(d.y, oof), 4),
                     AUC_GWS=round(roc_auc_score(d.T1D_P < 5e-8, oof), 4), base_rate=round(d.y.mean(), 5),
                     w_max=round(w.max(), 1), new_loci=len(newc), lost_HM3_loci=len(lost), MVP_new=rep(newc))
    if name == "full":
        print("\nFeature importance (gain):\n", imp.round(1).head(22).to_string())
        newc.assign(w=w[newc.index]).to_csv(f"{R}/results/model/xgb_new_loci.tsv", sep="\t", index=False)
        # Control: near-miss loci not pushed over the threshold by the weights (5e-8 <= P < 1e-5)
        near = d[(d.T1D_P >= 5e-8) & (d.T1D_P < 1e-5) & ~known & (pw >= 5e-8)]
        res[name]["MVP_nearmiss_control"] = rep(clump(near, "T1D_P"))
        res[name]["MVP_known_loci"] = rep(clump(d[d.T1D_P < 5e-8], "T1D_P"))

out.to_csv(f"{R}/work/model/xgb_oof_weights.tsv.gz", sep="\t", index=False)
print(json.dumps(res, indent=1, default=float, ensure_ascii=False))
json.dump(res, open(f"{R}/results/model/xgb_baseline_summary.json", "w"), indent=1, default=float, ensure_ascii=False)
