"""多人种验证（PleioMambaGWAS / PleioPrior 项目）。
独立复制集 R = 不在 McGrail 中的 6 个队列：MVP EUR/AFR/HIS（电子病历诊断）+ T1DGC AFR/HIS、BBJ ASN（临床诊断）。
① 25 个预测新位点在 R 中的固定效应 IVW meta（等位基因对齐到 McGrail A1），并按人种、诊断类型分别给出
③ 前瞻检验：McGrail 中仅提示性（5e-8 ≤ P < 1e-4）、远离已知位点的独立位点，先验分数能否预测其在 R 中复制
   （同向且 R 的 P < 0.05），logistic 回归调整 McGrail |Z|
② 联合分析：McGrail + R 的 IVW，25 个新位点是否达到 P < 5e-8
"""
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy.stats import norm, binomtest
from sklearn.metrics import roc_auc_score
import sys
R = "."; PLAB = sys.argv[1] if len(sys.argv) > 1 else "AGF_ZS"
WCOL = "w_ZS" if PLAB.endswith("ZS") else "w_MT"   # out-of-fold prior column for this setting
COH = {"EUR_MVP": ("EUR", "EHR"), "AFR_MVP": ("AFR", "EHR"), "HIS_MVP": ("HIS", "EHR"),
       "AFR_T1DGC": ("AFR", "clinical"), "HIS_T1DGC": ("HIS", "clinical"), "ASN_BBJ": ("ASN", "clinical")}
key = lambda c, p, a, b: f"{c}:{p}:" + ":".join(sorted([a, b]))

b = pd.read_csv(f"{R}/work/model/fullsnp_base.tsv.gz", sep="\t")
F = pd.read_csv(f"{R}/results/model/new_loci_final_{PLAB}.tsv", sep="\t")
new = F[["locus", "A1", "A2", "nearest_gene", "tier", "final_tier"]].copy()
new[["CHR", "POS38"]] = new.locus.str.split(":", expand=True).astype(int)
new = new.merge(b, on=["CHR", "POS38", "A1", "A2"])

# ③ 的候选：McGrail 提示性、远离已知（与新位点表同一已知定义）、500 kb 贪心 clump
lead = pd.read_csv(f"{R}/results/compare/EUR_GWAS.lead_loci.tsv", sep="\t"); lead = lead[~lead.MHC][["CHR", "POS"]]
gc = pd.read_csv(f"{R}/work/model/gwascat_T1D_associations.tsv", sep="\t"); gc = gc[(gc.p < 5e-8) & gc["loc"].astype(str).str.contains(":")]
gc[["CHR", "POS"]] = gc["loc"].str.split(":", expand=True); gc = gc[gc.CHR.str.fullmatch(r"\d+")].astype({"CHR": int, "POS": int})
K = pd.concat([lead, gc[["CHR", "POS"]]])
s = b[(b.T1D_P >= 5e-8) & (b.T1D_P < 1e-4)].sort_values("T1D_P")
far = np.ones(len(s), bool)
for c, g in K.groupby("CHR"):
    m = (s.CHR == c).to_numpy(); kp = np.sort(g.POS.to_numpy()); x = s.POS38.to_numpy()[m]
    j = np.clip(np.searchsorted(kp, x), 1, len(kp) - 1); d = np.minimum(np.abs(x - kp[j - 1]), np.abs(kp[j] - x))
    far[np.where(m)[0][d < 5e5]] = False
s = s[far]; keep = []; kd = {}
for i, (c, p) in enumerate(zip(s.CHR, s.POS38)):
    L = kd.setdefault(c, [])
    if all(abs(p - q) >= 5e5 for q in L): L.append(p); keep.append(i)
cand = s.iloc[keep].copy(); print("③ 候选提示性独立位点:", len(cand), flush=True)

# 先验分数（XGBoost 多任务 + FINDOR + AlphaGenome；最近 HM3 SNP）
w = pd.read_csv(f"{R}/work/model/xgb_multitask_oof_agf.tsv.gz", sep="\t", usecols=["SNP", WCOL]).rename(columns={"SNP": "HM3_SNP", WCOL: "w_prior"})
cand = cand.merge(w, on="HM3_SNP", how="left"); new = new.merge(w, on="HM3_SNP", how="left")

need = pd.concat([new[["CHR", "POS38", "A1", "A2"]], cand[["CHR", "POS38", "A1", "A2"]]]).drop_duplicates()
need["k"] = [key(c, p, a, b_) for c, p, a, b_ in zip(need.CHR, need.POS38, need.A1, need.A2)]
NK = set(need.k)
res = {}
for coh in COH:
    x = pd.read_csv(f"{R}/work/std/{coh}.tsv.gz", sep="\t", usecols=["CHR", "POS", "A1", "A2", "BETA", "SE"], dtype={"CHR": str})
    x = x[x.CHR.isin([str(c) for c in range(1, 23)])]
    x["k"] = [key(c, p, a, b_) for c, p, a, b_ in zip(x.CHR, x.POS, x.A1, x.A2)]
    x = x[x.k.isin(NK) & (x.SE > 0)].drop_duplicates("k").set_index("k"); res[coh] = x
    print(coh, "匹配:", len(x), flush=True)

def ivw(df, cohorts):
    """对 df（含 CHR POS38 A1 A2）在给定队列上做 IVW，效应对齐到 df 的 A1。"""
    num = np.zeros(len(df)); den = np.zeros(len(df)); n = np.zeros(len(df), int)
    ks = [key(c, p, a, b_) for c, p, a, b_ in zip(df.CHR, df.POS38, df.A1, df.A2)]
    for coh in cohorts:
        x = res[coh].reindex(ks); ok = x.BETA.notna().to_numpy()
        sgn = np.where(x.A1.to_numpy() == df.A1.to_numpy(), 1, -1)
        bb = np.where(ok, sgn * x.BETA.to_numpy(), 0); ww = np.where(ok, 1 / x.SE.to_numpy() ** 2, 0)
        num += ww * bb; den += ww; n += ok
    with np.errstate(invalid="ignore", divide="ignore"):
        z = num / np.sqrt(den)
    return z, n

ALL = list(COH); EHR = [c for c in COH if COH[c][1] == "EHR"]; CLIN = [c for c in COH if COH[c][1] == "clinical"]
# ---------- ① ----------
new["R_Z"], new["R_ncoh"] = ivw(new, ALL)
new["R_P"] = 2 * norm.sf(np.abs(new.R_Z))
for lab, cs in [("EHR", EHR), ("CLIN", CLIN)] + [(a, [c for c in COH if COH[c][0] == a]) for a in ["EUR", "AFR", "HIS", "ASN"]]:
    new[f"Z_{lab}"], _ = ivw(new, cs)
same = np.sign(new.R_Z) == np.sign(new.T1D_Z)
new["rep"] = np.select([same & (new.R_P < 0.05 / len(new)), same & (new.R_P < 0.05), same], ["Bonferroni", "nominal", "same_dir"], "opposite")
# ---------- ② 联合（McGrail Z 与 R 的 Z 按信息量合并：近似用 Stouffer，权重 = sqrt(有效信息)） ----------
g = pd.read_csv(f"{R}/work/std/EUR_GWAS.tsv.gz", sep="\t", usecols=["CHR", "POS", "A1", "A2", "BETA", "SE"], dtype={"CHR": str})
g = g[g.CHR.isin([str(c) for c in range(1, 23)])].astype({"CHR": int}).rename(columns={"POS": "POS38"})
gg = new[["CHR", "POS38", "A1", "A2"]].merge(g, on=["CHR", "POS38", "A1", "A2"], how="left")
numR = np.zeros(len(new)); denR = np.zeros(len(new))
ks = [key(c, p, a, b_) for c, p, a, b_ in zip(new.CHR, new.POS38, new.A1, new.A2)]
for coh in ALL:
    x = res[coh].reindex(ks); ok = x.BETA.notna().to_numpy(); sgn = np.where(x.A1.to_numpy() == new.A1.to_numpy(), 1, -1)
    numR += np.where(ok, sgn * x.BETA / x.SE ** 2, 0); denR += np.where(ok, 1 / x.SE ** 2, 0)
wG = 1 / gg.SE.to_numpy() ** 2
new["joint_Z"] = (wG * gg.BETA.to_numpy() + numR) / np.sqrt(wG + denR); new["joint_P"] = 2 * norm.sf(np.abs(new.joint_Z))
cols = ["final_tier", "locus", "nearest_gene", "T1D_Z", "R_Z", "R_P", "R_ncoh", "Z_EHR", "Z_CLIN", "Z_EUR", "Z_AFR", "Z_HIS", "Z_ASN", "rep", "joint_P"]
new = new.sort_values("R_P"); new[cols].to_csv(f"{R}/results/model/new_loci_multiancestry_{PLAB}.tsv", sep="\t", index=False)
pd.set_option("display.width", 250); print(new[cols].round(3).to_string(index=False))
print("\n① 同向:", int(same.sum()), "/", len(new), "| 二项 p =", round(binomtest(int(same.sum()), len(new), 0.5).pvalue, 4),
      "| 复制分级:", new.rep.value_counts().to_dict(), "| 联合 P<5e-8:", int((new.joint_P < 5e-8).sum()))
for lab in ["EHR", "CLIN", "AFR", "HIS", "ASN"]:
    z = new[f"Z_{lab}"]; ok = z.notna(); sd = (np.sign(z[ok]) == np.sign(new.T1D_Z[ok]))
    print(f"   {lab}: 有数据 {int(ok.sum())} | 同向 {int(sd.sum())} | 二项 p {binomtest(int(sd.sum()), int(ok.sum()), 0.5).pvalue:.3f}")
# ---------- ③ ----------
cand["R_Z"], cand["R_ncoh"] = ivw(cand, ALL); cand = cand[cand.R_ncoh > 0 & cand.w_prior.notna()]
cand = cand[cand.w_prior.notna()]
cand["y"] = ((np.sign(cand.R_Z) == np.sign(cand.T1D_Z)) & (2 * norm.sf(np.abs(cand.R_Z)) < 0.05)).astype(int)
cand["lw"] = np.log(cand.w_prior); cand["lwz"] = (cand.lw - cand.lw.mean()) / cand.lw.std(); cand["az"] = np.abs(cand.T1D_Z)
fit = sm.Logit(cand.y, sm.add_constant(cand[["lwz", "az"]])).fit(disp=0)
cand["tert"] = pd.qcut(cand.lw.rank(method="first"), 3, labels=["low", "mid", "high"])
print("\n③ 候选位点:", len(cand), "| 复制率按先验三分位:", cand.groupby("tert", observed=True).y.mean().round(3).to_dict())
print(f"   先验每 1 SD 的复制 OR = {np.exp(fit.params.lwz):.2f} (p = {fit.pvalues.lwz:.2e})，已调整 McGrail |Z|；AUC(先验) = {roc_auc_score(cand.y, cand.lw):.3f}")
cand.to_csv(f"{R}/results/model/prospective_check_{PLAB}.tsv", sep="\t", index=False)
