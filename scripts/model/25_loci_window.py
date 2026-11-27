"""Loci recounted with the McGrail 2026 definition: after PLINK clumping (r2 < 0.1, 10 Mb), each independent signal gets a +-500 kb window,
and signals with overlapping windows are merged into one locus (chain merging = neighbouring signals < 1 Mb apart). Locus lead = signal with the smallest v.
New locus (conservative): no signal of the locus lies within +-500 kb of a known T1D locus (McGrail leads + GWAS Catalog T1D P < 5e-8).
Usage: python -I -X utf8 25_loci_window.py <label> ...   (reads work/model/clump_full/<label>.clumped and fullsnp_v_<label>)
"""
import sys, json
import numpy as np, pandas as pd
R = "."
lead = pd.read_csv(f"{R}/results/compare/EUR_GWAS.lead_loci.tsv", sep="\t"); lead = lead[~lead.MHC][["CHR", "POS"]]
gc = pd.read_csv(f"{R}/work/model/gwascat_T1D_associations.tsv", sep="\t"); gc = gc[(gc.p < 5e-8) & gc["loc"].astype(str).str.contains(":")]
gc[["CHR", "POS"]] = gc["loc"].str.split(":", expand=True); gc = gc[gc.CHR.str.fullmatch(r"\d+")].astype({"CHR": int, "POS": int})
K = pd.concat([lead, gc[["CHR", "POS"]]])
near_known = lambda c, p: bool((np.abs(K[K.CHR == c].POS - p) < 5e5).any())
out = {}
labels = sys.argv[1:]
for lab in labels:
    src = lab if lab != "P" else next(l for l in labels if l != "P")
    x = pd.read_csv(f"{R}/work/model/fullsnp_v_{src}.tsv.gz", sep="\t")
    if lab == "P": x["v"] = x.T1D_P.clip(lower=1e-20)
    c = pd.read_csv(f"{R}/work/model/clump_full/{lab}.clumped", sep=r"\s+")[["SNP"]]
    s = c.merge(x, left_on="SNP", right_on="REF_ID").sort_values(["CHR", "POS38"]).reset_index(drop=True)
    s = s[s.v < 5e-8]
    loc_id = np.zeros(len(s), int); k = -1; prev = (None, -1e18)
    for i, (ch, p) in enumerate(zip(s.CHR, s.POS38)):
        if ch != prev[0] or p - prev[1] >= 1e6: k += 1          # +-500 kb windows do not overlap -> new locus
        loc_id[i] = k; prev = (ch, p)
    s["locus_id"] = loc_id
    s["near_known"] = [near_known(a, b) for a, b in zip(s.CHR, s.POS38)]
    g = s.groupby("locus_id")
    L = s.loc[g.v.idxmin()].copy()
    L["n_signals"] = g.size().to_numpy(); L["known"] = g.near_known.any().to_numpy()
    L["start"] = g.POS38.min().to_numpy() - 500000; L["end"] = g.POS38.max().to_numpy() + 500000
    L.to_csv(f"{R}/results/model/loci_window_{lab}.tsv", sep="\t", index=False)
    n = L[~L.known & L.MVP_Z.notna()]
    same = int((np.sign(n.MVP_Z) == np.sign(n.T1D_Z)).sum())
    out[lab] = dict(GWS_loci=int(len(L)), new=int((~L.known).sum()), MVP_same_dir=same, MVP_n=int(len(n)))
    print(lab, out[lab], flush=True)
json.dump(out, open(f"{R}/results/model/loci_window_summary.json", "w"), indent=1)
