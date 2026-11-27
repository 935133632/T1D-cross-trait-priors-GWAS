"""QC and annotation of new loci (window-based loci of a given prior, full variant set).
QC: EAF, per-SNP sample fraction (whether only some cohorts contribute), INFO, regional support (number of SNPs with P < 1e-5 within +-250 kb)
Annotation: genes within +-250 kb (NCBI37, via the hg19 coordinate of the nearest HapMap3 SNP), max auxiliary |Z| within +-250 kb,
      AlphaGenome immune-specific effect (maximum over scored SNPs within +-50 kb), MVP EUR results
Tiers: A = MVP same direction and Bonferroni; B = MVP same direction P < 0.05; C = MVP same direction; D = MVP opposite or QC issue
Usage: python -I -X utf8 20_annotate_new_loci.py [label=AGF_MT]
"""
import sys
import numpy as np, pandas as pd
R = "."; lab = sys.argv[1] if len(sys.argv) > 1 else "AGF_MT"
AUX = ["HT_2026", "HT_Sakaue", "RA", "SLE", "CEL", "VIT", "IBD", "PSO", "MS", "ACNE", "PSC", "SSC", "PBC", "JIA", "GRAVES"]
L = pd.read_csv(f"{R}/results/model/loci_window_{lab}.tsv", sep="\t"); L = L[~L.known].copy()
print("new loci:", len(L), flush=True)
b = pd.read_csv(f"{R}/work/model/fullsnp_base.tsv.gz", sep="\t")
g = pd.read_csv(f"{R}/work/std/EUR_GWAS.tsv.gz", sep="\t", usecols=["CHR", "POS", "A1", "A2", "N", "NEFF", "INFO"])
g = g[g.CHR.astype(str).isin([str(c) for c in range(1, 23)])].astype({"CHR": int}).rename(columns={"POS": "POS38"})
Nmax = g.N.max()
h = pd.read_csv(f"{R}/work/model/features_hm3.tsv.gz", sep="\t", usecols=["SNP", "CHR", "BP", "POS38"] + [f"Z_{t}" for t in AUX])
ag = pd.read_csv(f"{R}/work/alphagenome/ag_features.tsv.gz", sep="\t")
hag = h[["SNP", "CHR", "POS38"]].merge(ag, on="SNP")
gene = pd.read_csv("resources/NCBI37.3.gene.loc", sep="\t", header=None,
                   names=["ID", "CHR", "START", "STOP", "STRAND", "SYM"], dtype={"CHR": str})
gene = gene[gene.CHR.isin([str(c) for c in range(1, 23)])].astype({"CHR": int})

rows = []
for _, r in L.iterrows():
    c, p = int(r.CHR), int(r.POS38)
    x = b[(b.CHR == c) & (b.POS38 == p) & (b.A1 == r.A1) & (b.A2 == r.A2)].iloc[0]
    gg = g[(g.CHR == c) & (g.POS38 == p) & (g.A1 == r.A1) & (g.A2 == r.A2)]
    win = b[(b.CHR == c) & ((b.POS38 - p).abs() < 2.5e5)]
    hw = h[(h.CHR == c) & ((h.POS38 - p).abs() < 2.5e5)]
    bp19 = int(h.loc[h.SNP == x.HM3_SNP, "BP"].iloc[0])
    gw = gene[(gene.CHR == c) & (gene.STOP > bp19 - 2.5e5) & (gene.START < bp19 + 2.5e5)].copy()
    gw["d"] = np.where((gw.START <= bp19) & (gw.STOP >= bp19), 0, np.minimum((gw.START - bp19).abs(), (gw.STOP - bp19).abs()))
    gw = gw.sort_values("d")
    aux = {t: np.nanmax(np.abs(hw[f"Z_{t}"])) if hw[f"Z_{t}"].notna().any() else np.nan for t in AUX}
    sup = [f"{t}({aux[t]:.1f})" for t in sorted(aux, key=lambda t: -np.nan_to_num(aux[t])) if aux[t] > 4 and t != "ACNE"]
    aw = hag[(hag.CHR == c) & ((hag.POS38 - p).abs() < 5e4)]
    rows.append(dict(
        locus=f"{c}:{p}", variant=r.SNP, A1=r.A1, A2=r.A2, EAF=round(float(x.EAF), 3), T1D_Z=round(r.T1D_Z, 2), T1D_P=r.T1D_P, v=r.v,
        N_frac=round(float(gg.N.iloc[0]) / Nmax, 2) if len(gg) else np.nan, INFO=gg.INFO.iloc[0] if len(gg) else np.nan,
        n_P1e5_250kb=int((win.T1D_P < 1e-5).sum()), n_P1e4_250kb=int((win.T1D_P < 1e-4).sum()),
        nearest_gene=gw.SYM.iloc[0] if len(gw) else "", genes_250kb=",".join(gw.SYM.head(6)),
        aux_support=";".join(sup), n_aux_Z4=len(sup), max_aux=max(sup, key=lambda s: float(s.split("(")[1][:-1])) if sup else "",
        AG_RNA_imm_minus_other=round(aw.AG_RNA_SEQ_imm_minus_other.max(), 3) if len(aw) else np.nan,
        AG_DNASE_immune=round(aw.AG_DNASE_immune.max(), 3) if len(aw) else np.nan,
        MVP_Z=round(r.MVP_Z, 2) if pd.notna(r.MVP_Z) else np.nan, MVP_P=r.MVP_P))
A = pd.DataFrame(rows).sort_values("v")
n = A.MVP_Z.notna().sum(); same = np.sign(A.MVP_Z) == np.sign(A.T1D_Z)
qc = (np.minimum(A.EAF, 1 - A.EAF) < 0.02) | (A.N_frac < 0.7) | (A.n_P1e5_250kb < 2)
A["QC_flag"] = np.where(np.minimum(A.EAF, 1 - A.EAF) < 0.02, "lowMAF;", "") + np.where(A.N_frac < 0.7, "lowN;", "") + \
               np.where(A.n_P1e5_250kb < 2, "isolated;", "")
A["tier"] = np.select([same & (A.MVP_P < 0.05 / n), same & (A.MVP_P < 0.05), same & ~qc, same & qc],
                      ["A", "B", "C", "C*"], "D")
A.to_csv(f"{R}/results/model/new_loci_annotated_{lab}.tsv", sep="\t", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 40)
print(A[["tier", "locus", "EAF", "T1D_P", "v", "N_frac", "n_P1e5_250kb", "nearest_gene", "genes_250kb", "max_aux", "n_aux_Z4",
         "AG_RNA_imm_minus_other", "MVP_Z", "MVP_P", "QC_flag"]].to_string(index=False))
print("\ntiers:", A.tier.value_counts().to_dict())
