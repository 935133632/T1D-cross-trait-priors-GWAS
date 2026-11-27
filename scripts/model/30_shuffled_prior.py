"""Negative-control prior: the multi-task prior circularly shifted by half the genome (variants ordered by chromosome and position).
Keeps the prior's distribution but breaks its link to the location of true signals.
Output: work/model/shuf_prior.tsv.gz (SNP, w_SHUF)
"""
import numpy as np, pandas as pd
R = "."
d = pd.read_csv(f"{R}/work/model/xgb_multitask_oof_final.tsv.gz", sep="	", usecols=["SNP", "CHR", "BP", "w_MT"]).sort_values(["CHR", "BP"])
d["w_SHUF"] = np.roll(d.w_MT.to_numpy(), len(d) // 2)
d[["SNP", "w_SHUF"]].to_csv(f"{R}/work/model/shuf_prior.tsv.gz", sep="	", index=False)
