"""FINDOR 式功能先验（Kichaev 2019）：S-LDSC（baselineLD v2.3，111 个注释）估计各注释的 τ，
每个 SNP 的期望 χ² 增量 E_j = N·Σ_c τ_c ℓ(j,c) 作为先验。为避免同一数据重复使用，τ 留一染色体估计。
回归：χ²_j = 1 + N·a + N·Σ τ_c ℓ(j,c)，加权最小二乘（权重 1/[max(ℓ_w,1)·(1 + N h² ℓ_j / M)²]，两轮迭代）。
输出 work/model/findor_prior.tsv.gz（SNP, w_FINDOR）
"""
import numpy as np, pandas as pd
R = "."; B = "resources/1000G_ldscore"
d = pd.read_csv(f"{R}/work/ldsc/T1D_McGrail.txt", sep="\t", usecols=["SNP", "BETA", "SE", "N"])
d["chi2"] = (d.BETA / d.SE) ** 2
ld = pd.concat([pd.read_csv(f"{B}/baselineLD_v2.3/baselineLD_v2.3/baselineLD.{c}.l2.ldscore.gz", sep="\t") for c in range(1, 23)])
wl = pd.concat([pd.read_csv(f"{B}/weights/1000G_Phase3_weights_hm3_no_MHC/weights.hm3_noMHC.{c}.l2.ldscore.gz", sep="\t")
                for c in range(1, 23)])[["SNP", "L2"]].rename(columns={"L2": "LW"})
M = np.sum([np.loadtxt(f"{B}/baselineLD_v2.3/baselineLD_v2.3/baselineLD.{c}.l2.M_5_50") for c in range(1, 23)], axis=0)
ann = [c for c in ld.columns if c.endswith("L2")]
x = d.merge(ld, on="SNP").merge(wl, on="SNP")
x = x[x.chi2 < max(80, 0.001 * x.N.max())]                       # 同 LDSC：去掉极端 χ²
print("回归 SNP:", len(x), "| 注释:", len(ann), flush=True)
N = x.N.median(); L = x[ann].to_numpy(np.float64); y = x.chi2.to_numpy(); ltot = L[:, 0]   # baseL2 = 总 LD score

def fit(m):
    Xd = np.column_stack([np.ones(m.sum()), N * L[m]]); w = 1 / np.maximum(x.LW.to_numpy()[m], 1)
    for _ in range(2):
        sw = np.sqrt(w); coef = np.linalg.lstsq(Xd * sw[:, None], y[m] * sw, rcond=None)[0]
        h2 = max(np.dot(coef[1:], M), 1e-4); w = 1 / (np.maximum(x.LW.to_numpy()[m], 1) * (1 + N * h2 * ltot[m] / M[0]) ** 2)
    return coef[1:], h2

pr = pd.Series(np.nan, index=d.SNP)
allld = d[["SNP"]].merge(ld, on="SNP")
for c in range(1, 23):
    tau, h2 = fit((x.CHR != c).to_numpy())
    s = allld[allld.CHR == c]
    pr[s.SNP.to_numpy()] = N * s[ann].to_numpy() @ tau
    if c in (1, 11, 22): print(f"chr{c}: h2 {h2:.3f}", flush=True)
pr = pr.dropna(); pr = pr.clip(lower=np.quantile(pr, 0.001))
w = pr - pr.min() + 1e-3
pd.DataFrame({"SNP": pr.index, "w_FINDOR": (w / w.mean()).to_numpy()}).to_csv(f"{R}/work/model/findor_prior.tsv.gz", sep="\t", index=False)
print("先验 SNP:", len(pr), flush=True)
