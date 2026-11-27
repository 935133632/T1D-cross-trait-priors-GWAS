"""MTAG（Turley 2018）在 z 尺度上的实现：T1D + 15 个辅助性状，HM3 SNP。
模型：z_j = (Ω_jt / Ω_tt)·s + e_j，e ~ N(0, I)（I = LDSC 截距矩阵，含样本重叠）；
      Ω_ij = rg_ij·sqrt(g_i g_j)，g_i = 平均 χ²_i − 截距_i（平均每个 SNP 的遗传信号）。
GLS 估计 T1D 信号 s，并按 MTAG 的做法把 s 的方差扣除 ω_t ω_t'/ω_tt：
  ŝ = w'(Ω − ωω'/ω_tt + I)^{-1} z / [w'(Ω − ωω'/ω_tt + I)^{-1} w]，w = ω_t/ω_tt
缺失性状按缺失模式分组分别求解。输出 work/model/mtag_hm3.tsv.gz（SNP, MTAG_Z, MTAG_P）
"""
import numpy as np, pandas as pd
from scipy.stats import norm
R = "."
AUX = ["HT_2026", "HT_Sakaue", "RA", "SLE", "CEL", "VIT", "IBD", "PSO", "MS", "ACNE", "PSC", "SSC", "PBC", "JIA", "GRAVES"]
T = ["T1D"] + AUX
d = pd.read_csv(f"{R}/work/model/features_hm3.tsv.gz", sep="\t", usecols=["SNP", "T1D_Z"] + [f"Z_{t}" for t in AUX])
Z = d[["T1D_Z"] + [f"Z_{t}" for t in AUX]].to_numpy()
rg = pd.read_csv(f"{R}/results/ldsc/rg_matrix.tsv", sep="\t", index_col=0).loc[T, T].to_numpy()
I = pd.read_csv(f"{R}/results/ldsc/intercept_matrix.tsv", sep="\t", index_col=0).loc[T, T].to_numpy()
g = np.array([np.nanmean(Z[:, k] ** 2) - I[k, k] for k in range(len(T))]); g = np.maximum(g, 1e-4)
Om = rg * np.sqrt(np.outer(g, g)); Om = (Om + Om.T) / 2
print("g（每 SNP 平均遗传 χ²）:", dict(zip(T, g.round(3))), flush=True)
ok = ~np.isnan(Z); ok[:, 0] &= True
key = np.packbits(ok, axis=1, bitorder="little"); key = key[:, 0].astype(np.int64) + 256 * key[:, 1].astype(np.int64)
s = np.full(len(d), np.nan); se = np.full(len(d), np.nan)
for k in np.unique(key):
    r = np.where((key == k) & ok[:, 0])[0]
    if not len(r): continue
    j = np.where(ok[r[0]])[0]                                    # 本模式下有数据的性状（含 T1D=0）
    O, Ij = Om[np.ix_(j, j)], I[np.ix_(j, j)]; t = np.where(j == 0)[0][0]
    w = O[:, t] / O[t, t]
    S = O - np.outer(O[:, t], O[:, t]) / O[t, t] + Ij
    Si_w = np.linalg.solve(S, w); den = w @ Si_w
    s[r] = (Z[np.ix_(r, j)] @ Si_w) / den; se[r] = np.sqrt(1 / den)
zm = s / se
pd.DataFrame({"SNP": d.SNP, "MTAG_Z": zm, "MTAG_P": 2 * norm.sf(np.abs(zm))}).to_csv(f"{R}/work/model/mtag_hm3.tsv.gz", sep="\t", index=False)
print("MTAG: P<5e-8 SNP 数", int((2 * norm.sf(np.abs(zm)) < 5e-8).sum()), "| 原 T1D", int((2 * norm.sf(np.abs(Z[:, 0])) < 5e-8).sum()),
      "| 平均 χ² 原/MTAG", round(np.nanmean(Z[:, 0] ** 2), 3), round(np.nanmean(zm ** 2), 3), flush=True)
