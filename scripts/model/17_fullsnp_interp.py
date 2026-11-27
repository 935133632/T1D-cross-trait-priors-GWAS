"""全 SNP v 值：沿用在 HM3（代表性样本）上拟合好的稳定化 cFDR 函数 v(p, q)，对非 HM3 变异插值。
（直接在“P<1e-3 富集子集”上跑 fcfdr 会产生大量伪影，因为它用全部输入估计条件分布。）
做法：q 用最近 HM3 SNP 的先验（与 09_cfdr_eval.R 相同的秩正态 + 截断 ±2.576），按同样的 100 个 q 分位箱；
      箱内用 HM3 的 (log p, log v) 做单调插值；比该箱 HM3 最小 p 还小的，按该点的 v/p 比例外推。
用法: python -I 17_fullsnp_interp.py <label>=<HM3 先验文件>:<列名> ...
输出 work/model/fullsnp_v_<label>.tsv.gz（只含 P<1e-3 的变异，GWS 判定足够）
"""
import sys
import numpy as np, pandas as pd
from scipy.stats import norm, rankdata
R = "."; M = f"{R}/work/model"
b = pd.read_csv(f"{M}/fullsnp_base.tsv.gz", sep="\t")
b = b[b.T1D_P < 1e-3].copy(); b["P"] = b.T1D_P.clip(lower=1e-20)
print("全 SNP 中 P<1e-3:", len(b), flush=True)
for arg in sys.argv[1:]:
    lab, rest = arg.split("="); f, col = rest.split(":")
    w = pd.read_csv(f"{M}/{f}", sep="\t", usecols=["SNP", col]).dropna()
    w["q"] = np.clip(-norm.ppf((rankdata(w[col]) - 0.5) / len(w)), -2.576, 2.576)
    hv = pd.read_csv(f"{M}/cfdr_v_stable_{lab}.tsv.gz", sep="\t", usecols=["SNP", "T1D_P", f"v_{lab}"]).merge(w[["SNP", "q"]], on="SNP")
    hv["P"] = hv.T1D_P.clip(lower=1e-20)
    edges = np.quantile(hv.q, np.linspace(0, 1, 101)); edges[0], edges[-1] = -np.inf, np.inf
    hv["bin"] = np.clip(np.searchsorted(edges, hv.q, side="right") - 1, 0, 99)
    x = b.merge(w[["SNP", "q"]].rename(columns={"SNP": "HM3_SNP"}), on="HM3_SNP", how="left"); x["q"] = x.q.fillna(0)
    x["bin"] = np.clip(np.searchsorted(edges, x.q, side="right") - 1, 0, 99)
    v = np.full(len(x), np.nan)
    for k, g in hv.groupby("bin"):
        g = g.sort_values("P"); lp, lv = np.log(g.P.to_numpy()), np.log(np.maximum.accumulate(g[f"v_{lab}"].to_numpy()))
        ii = np.where(x.bin.to_numpy() == k)[0]; xp = np.log(x.P.to_numpy()[ii])
        out = np.interp(xp, lp, lv)
        lo = xp < lp[0]; out[lo] = xp[lo] + (lv[0] - lp[0])          # 低于 HM3 最小 p：按比例外推
        v[ii] = np.exp(out)
    x["v"] = np.minimum(v, 1)
    art = ((x.v < 5e-8) & (x.T1D_P > 1e-4)).sum()
    print(f"{lab} | v<5e-8: {(x.v < 5e-8).sum()} | p<5e-8: {(x.T1D_P < 5e-8).sum()} | 伪影: {art}", flush=True)
    x[["CHR", "POS38", "A1", "A2", "REF_ID", "T1D_Z", "T1D_P", "MVP_Z", "MVP_P", "v"]].to_csv(f"{M}/fullsnp_v_{lab}.tsv.gz", sep="\t", index=False)
