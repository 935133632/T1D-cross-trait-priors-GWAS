"""Conditional analysis of new loci (approximate COJO, one pair at a time): signed r (PLINK --r, 1000G EUR hg38) between each new lead and all known T1D leads within 2 Mb
(McGrail GWS leads + GWAS Catalog T1D P < 5e-8); conditional Z: z_c = (z_new - r * z_known) / sqrt(1 - r^2), using the known lead with the largest r^2.
Usage: python -I -X utf8 21_conditional.py [label=AGF_MT]
"""
import sys, os, subprocess
import numpy as np, pandas as pd
from scipy.stats import norm
R = "."; lab = sys.argv[1] if len(sys.argv) > 1 else "AGF_MT"
W = f"{R}/work/model/cond"; os.makedirs(W, exist_ok=True)
PLINK = "resources/plink/plink"; REF = "resources/1000G_hg38/1KG.EUR.hg38"
A = pd.read_csv(f"{R}/results/model/new_loci_annotated_{lab}.tsv", sep="\t")
b = pd.read_csv(f"{R}/work/model/fullsnp_base.tsv.gz", sep="\t", usecols=["CHR", "POS38", "A1", "A2", "T1D_Z", "T1D_P", "REF_ID"]).dropna(subset=["REF_ID"])
lead = pd.read_csv(f"{R}/results/compare/EUR_GWAS.lead_loci.tsv", sep="\t"); lead = lead[~lead.MHC][["CHR", "POS"]]
gc = pd.read_csv(f"{R}/work/model/gwascat_T1D_associations.tsv", sep="\t"); gc = gc[(gc.p < 5e-8) & gc["loc"].astype(str).str.contains(":")]
gc[["CHR", "POS"]] = gc["loc"].str.split(":", expand=True); gc = gc[gc.CHR.str.fullmatch(r"\d+")].astype({"CHR": int, "POS": int})
K = pd.concat([lead, gc[["CHR", "POS"]]]).drop_duplicates()
K = K.merge(b.rename(columns={"POS38": "POS"}), on=["CHR", "POS"]).drop_duplicates(["CHR", "POS"])   # known leads present in these data
bim = pd.read_csv(f"{REF}.bim", sep="\t", header=None, usecols=[1, 4], names=["ID", "B1"]).set_index("ID").B1
out = []
for _, r in A.iterrows():
    c, p = map(int, r.locus.split(":"))
    kn = K[(K.CHR == c) & ((K.POS - p).abs() < 2e6)]
    row = dict(locus=r.locus, variant=r.variant, n_known_2Mb=len(kn), max_r2=0.0, known_lead="", z=r.T1D_Z, z_cond=r.T1D_Z)
    if len(kn):
        ids = [r.variant] + kn.REF_ID.tolist()
        pd.Series(ids).to_csv(f"{W}/ids.txt", index=False, header=False)
        subprocess.run([PLINK, "--bfile", REF, "--extract", f"{W}/ids.txt", "--ld-snp", r.variant, "--r", "--ld-window-kb", "2100",
                        "--ld-window", "999999", "--ld-window-r2", "0", "--out", f"{W}/ld"], check=True, capture_output=True)
        if os.path.exists(f"{W}/ld.ld"):
            ld = pd.read_csv(f"{W}/ld.ld", sep=r"\s+"); ld = ld[ld.SNP_B != r.variant]
            if len(ld):
                ld = ld.merge(kn[["REF_ID", "A1", "T1D_Z", "POS"]], left_on="SNP_B", right_on="REF_ID")
                s_new = 1 if bim[r.variant] == r.A1 else -1                      # sign of r is relative to the bim A1; align to the A1 of these data
                ld["r_al"] = ld.R * s_new * np.where([bim[i] for i in ld.SNP_B] == ld.A1, 1, -1)
                k = ld.loc[(ld.r_al ** 2).idxmax()]
                zc = (r.T1D_Z - k.r_al * k.T1D_Z) / np.sqrt(max(1 - k.r_al ** 2, 1e-6))
                row.update(max_r2=round(k.r_al ** 2, 4), known_lead=f"{c}:{int(k.POS)}", z_known=round(k.T1D_Z, 2), z_cond=round(zc, 2))
        for f in ["ld.ld", "ld.log", "ld.nosex"]:
            if os.path.exists(f"{W}/{f}"): os.remove(f"{W}/{f}")
    row["P_cond"] = 2 * norm.sf(abs(row["z_cond"])); out.append(row)
C = pd.DataFrame(out)
C.to_csv(f"{R}/results/model/new_loci_conditional_{lab}.tsv", sep="\t", index=False)
pd.set_option("display.width", 200); print(C.to_string(index=False))
