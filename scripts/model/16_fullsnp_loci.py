"""Locus counts on the full variant set (McGrail 2026 definition): PLINK clumping (1000G EUR hg38, r2 0.1, 10 Mb) -> merging within 500 kb;
known = McGrail GWS leads +-500 kb or any GWAS Catalog T1D association at P < 5e-8 +-500 kb; new loci checked in MVP EUR (including Bonferroni).
Usage: python -I 16_fullsnp_loci.py <label> ...   (reads work/model/fullsnp_v_<label>.tsv.gz; label P uses the T1D P values themselves)
"""
import sys, os, subprocess, json
import numpy as np, pandas as pd
from scipy.stats import binomtest
R = "."; W = f"{R}/work/model/clump_full"; os.makedirs(W, exist_ok=True)
PLINK = "resources/plink/plink"; REF = "resources/1000G_hg38/1KG.EUR.hg38"
lead = pd.read_csv(f"{R}/results/compare/EUR_GWAS.lead_loci.tsv", sep="\t"); lead = lead[~lead.MHC][["CHR", "POS"]]
gc = pd.read_csv(f"{R}/work/model/gwascat_T1D_associations.tsv", sep="\t")
gc = gc[(gc.p < 5e-8) & gc["loc"].astype(str).str.contains(":")]
gc[["CHR", "POS"]] = gc["loc"].str.split(":", expand=True); gc = gc[gc.CHR.str.fullmatch(r"\d+")].astype({"CHR": int, "POS": int})
K = pd.concat([lead, gc[["CHR", "POS"]]])
known = lambda c, p: bool((np.abs(K[K.CHR == c].POS - p) < 5e5).any())
out = {}
for lab in sys.argv[1:]:
    src = lab if lab != "P" else next(l for l in sys.argv[1:] if l != "P")   # P values only: take T1D P from any prior file (all P < 1e-3 variants are present)
    x = pd.read_csv(f"{R}/work/model/fullsnp_v_{src}.tsv.gz", sep="\t")
    if lab == "P": x["v"] = x.T1D_P.clip(lower=1e-20)
    s = x[(x.v < 5e-8)].copy()
    noid = s.REF_ID.isna().sum()
    s2 = s[s.REF_ID.notna()]
    f = f"{W}/{lab}"; s2[["REF_ID", "v"]].rename(columns={"REF_ID": "SNP", "v": "P"}).to_csv(f + ".assoc", sep="\t", index=False)
    subprocess.run([PLINK, "--bfile", REF, "--clump", f + ".assoc", "--clump-p1", "5e-8", "--clump-p2", "1", "--clump-r2", "0.1",
                    "--clump-kb", "10000", "--out", f], check=True, capture_output=True)
    c = pd.read_csv(f + ".clumped", sep=r"\s+")[["SNP"]].merge(s2, left_on="SNP", right_on="REF_ID").sort_values("v")
    keep = []
    for i, r in c.iterrows():
        if not any(r.CHR == k[0] and abs(r.POS38 - k[1]) < 5e5 for k in keep): keep.append((r.CHR, r.POS38, i))
    L = c.loc[[k[2] for k in keep]].copy(); L["known"] = [known(a, b) for a, b in zip(L.CHR, L.POS38)]
    L.to_csv(f"{R}/results/model/fullsnp_loci_{lab}.tsv", sep="\t", index=False)
    n = L[~L.known & L.MVP_Z.notna()]
    same = np.sign(n.MVP_Z) == np.sign(n.T1D_Z); bon = same & (n.MVP_P < 0.05 / max(len(n), 1))
    out[lab] = dict(GWS_loci=int(len(L)), new=int((~L.known).sum()), no_ref_id_snps=int(noid), MVP_n=int(len(n)),
                    MVP_same_dir=int(same.sum()), MVP_bonf=int(bon.sum()), MVP_bonf_snps=n.SNP[bon].tolist())
    print(lab, json.dumps(out[lab]), flush=True)
json.dump(out, open(f"{R}/results/model/fullsnp_loci_summary.json", "w"), indent=1)
