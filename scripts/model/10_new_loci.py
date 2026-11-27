"""Count cFDR new loci with the McGrail 2026 locus definition and check them in MVP EUR.
Locus definition (as in the discovery study): PLINK 1.9 clumping (r2 0.1, 10 Mb, 1000G EUR) to independent signals, then signals within 500 kb merged into one locus.
Known loci (a hit on either list counts as known; lead +-500 kb, hg38):
  1) McGrail genome-wide significant leads (our lead_loci table, including non-HapMap3 leads)
  2) all T1D associations at P < 5e-8 in the GWAS Catalog (including the regions of the 10 known loci not significant in the discovery study)
  strict: 2) uses all studies; noMVP: 2) drops the MVP PheWAS (Verma 2024, PMID 39024449) because MVP is the validation cohort
Usage: python -I 10_new_loci.py <v file> <columns...>   (column 'P' means P values only)
"""
import sys, os, subprocess, json
import numpy as np, pandas as pd
from scipy.stats import binomtest

R = "."; W = f"{R}/work/model/clump"; os.makedirs(W, exist_ok=True)
PLINK = "resources/plink/plink"; REF = "resources/1kg.v3/EUR"
vf, cols = sys.argv[1], sys.argv[2:]
d = pd.read_csv(vf, sep="\t")
if "P" in cols and "P" not in d: d["P"] = d.T1D_P.clip(lower=1e-20)

lead = pd.read_csv(f"{R}/results/compare/EUR_GWAS.lead_loci.tsv", sep="\t")
lead = lead[~lead.MHC][["CHR", "POS"]]
gc = pd.read_csv(f"{R}/work/model/gwascat_T1D_associations.tsv", sep="\t")
gc = gc[(gc.p < 5e-8) & gc["loc"].astype(str).str.contains(":")]
gc[["CHR", "POS"]] = gc["loc"].str.split(":", expand=True)
gc = gc[gc.CHR.str.fullmatch(r"\d+")].astype({"CHR": int, "POS": int})
gc = gc[~((gc.CHR == 6) & (gc.POS > 25e6) & (gc.POS < 34e6))]
KNOWN = {"strict": pd.concat([lead, gc[["CHR", "POS"]]]),
         "noMVP": pd.concat([lead, gc[gc.pmid.astype(str) != "39024449"][["CHR", "POS"]]])}

def is_known(ch, pos, K):
    k = K[K.CHR == ch]; return bool((np.abs(k.POS - pos) < 5e5).any())

def loci(col, thr):
    x = d[d[col].notna()][["SNP", col]].rename(columns={col: "P"})
    f = f"{W}/{col}_{thr:g}"
    x.to_csv(f + ".assoc", sep="\t", index=False)
    subprocess.run([PLINK, "--bfile", REF, "--clump", f + ".assoc", "--clump-p1", str(thr), "--clump-p2", "1",
                    "--clump-r2", "0.1", "--clump-kb", "10000", "--out", f], check=True, capture_output=True)
    if not os.path.exists(f + ".clumped"): return pd.DataFrame()
    c = pd.read_csv(f + ".clumped", sep=r"\s+")[["CHR", "SNP", "BP", "P"]]
    c = c.merge(d[["SNP", "POS38", "T1D_Z", "T1D_P", "MVP_Z", "MVP_P"]], on="SNP").sort_values("P")
    keep = []                                     # merge within 500 kb into one locus, keeping the most significant
    for i, r in c.iterrows():
        if not any(r.CHR == k[0] and abs(r.BP - k[1]) < 5e5 for k in keep): keep.append((r.CHR, r.BP, i))
    L = c.loc[[k[2] for k in keep]].copy()
    for nm, K in KNOWN.items(): L[f"known_{nm}"] = [is_known(a, b, K) for a, b in zip(L.CHR, L.POS38)]
    return L

def rep(x):
    x = x[x.MVP_Z.notna()]
    if not len(x): return dict(n=0)
    s = np.sign(x.MVP_Z) == np.sign(x.T1D_Z); r = s & (x.MVP_P < 0.05)
    return dict(n=int(len(x)), sign=round(s.mean(), 3), p_sign=float(binomtest(int(s.sum()), len(x), 0.5).pvalue),
                rep05=round(r.mean(), 3), p_rep=float(binomtest(int(r.sum()), len(x), 0.025).pvalue))

out = {}
for col in cols:
    v = d[col].dropna().sort_values().to_numpy(); n = len(v)
    bh = v[np.where(v <= 0.05 * np.arange(1, n + 1) / n)[0].max()]        # threshold for BH FDR 5%
    res = {}
    for lab, thr in [("GWS", 5e-8), ("FDR05", bh)]:
        L = loci(col, thr)
        L.to_csv(f"{R}/results/model/loci_{col}_{lab}.tsv", sep="\t", index=False)
        res[lab] = dict(threshold=float(thr), loci=int(len(L)),
                        new_strict=int((~L.known_strict).sum()), new_noMVP=int((~L.known_noMVP).sum()),
                        MVP_new_strict=rep(L[~L.known_strict]), MVP_new_noMVP=rep(L[~L.known_noMVP]))
    out[col] = res; print(col, json.dumps(res), flush=True)
json.dump(out, open(f"{R}/results/model/new_loci_{os.path.basename(vf).split('.')[0]}.json", "w"), indent=1)
