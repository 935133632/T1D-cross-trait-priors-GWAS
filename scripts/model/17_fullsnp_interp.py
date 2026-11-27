"""v values for the full variant set: reuse the stabilized cFDR function v(p, q) fitted on HapMap3 (a representative sample) and interpolate for other variants.
(Running fcfdr directly on the P < 1e-3 enriched subset produces many artefacts, because it estimates the conditional distribution from all of its input.)
Method: q is the prior of the nearest HapMap3 SNP (same rank-normal transform and +-2.576 clipping as 09_cfdr_eval.R), with the same 100 q quantile bins;
      within a bin, monotone interpolation of HapMap3 (log p, log v); below the smallest HapMap3 p in the bin, proportional extrapolation by that point's v/p.
Usage: python -I 17_fullsnp_interp.py <label>=<HapMap3 prior file>:<column> ...
Output: work/model/fullsnp_v_<label>.tsv.gz (variants with P < 1e-3 only, sufficient for genome-wide significance calls)
"""
import sys
import numpy as np, pandas as pd
from scipy.stats import norm, rankdata
R = "."; M = f"{R}/work/model"
b = pd.read_csv(f"{M}/fullsnp_base.tsv.gz", sep="\t")
b = b[b.T1D_P < 1e-3].copy(); b["P"] = b.T1D_P.clip(lower=1e-20)
print("full set, P<1e-3:", len(b), flush=True)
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
        lo = xp < lp[0]; out[lo] = xp[lo] + (lv[0] - lp[0])          # below the smallest HapMap3 p: proportional extrapolation
        v[ii] = np.exp(out)
    x["v"] = np.minimum(v, 1)
    art = ((x.v < 5e-8) & (x.T1D_P > 1e-4)).sum()
    print(f"{lab} | v<5e-8: {(x.v < 5e-8).sum()} | p<5e-8: {(x.T1D_P < 5e-8).sum()} | artefacts: {art}", flush=True)
    x[["CHR", "POS38", "A1", "A2", "REF_ID", "T1D_Z", "T1D_P", "MVP_Z", "MVP_P", "v"]].to_csv(f"{M}/fullsnp_v_{lab}.tsv.gz", sep="\t", index=False)
