"""T2D misclassification check for new loci (T2DGGI EUR, Suzuki 2024 Nature; hg19; includes MVP, so used only for this check, never in the model).
If a fraction f of T1D cases are misclassified T2D, the T1D effect produced by misclassification alone is about f * beta_T2D (same direction).
Rule: ratio = beta_T1D / beta_T2D. Same direction and |ratio| <= 0.2 -> consistent with misclassification (questionable);
      opposite direction, |ratio| > 0.5, or T2D P > 0.01 at the lead -> not explained by misclassification.
Coordinates: leads are moved to hg19 with the hg19-hg38 offset of the nearest HapMap3 SNP, then matched exactly on alleles.
"""
import sys, numpy as np, pandas as pd
R = "."; lab = sys.argv[1] if len(sys.argv) > 1 else "AGF_ZS"
F = pd.read_csv(f"{R}/results/model/new_loci_final_{lab}.tsv", sep="\t")
b = pd.read_csv(f"{R}/work/model/fullsnp_base.tsv.gz", sep="\t", usecols=["CHR", "POS38", "A1", "A2", "HM3_SNP"])
h = pd.read_csv(f"{R}/work/model/features_hm3.tsv.gz", sep="\t", usecols=["SNP", "BP", "POS38"]).set_index("SNP")
g = pd.read_csv(f"{R}/work/std/EUR_GWAS.tsv.gz", sep="\t", usecols=["CHR", "POS", "A1", "A2", "BETA", "SE"])
g = g[g.CHR.astype(str).isin([str(c) for c in range(1, 23)])].astype({"CHR": int})
t = pd.read_csv("resources/T2DGGI_EUR/EUR_Metal_LDSC-CORR_Neff.v2.txt", sep="\t",
                usecols=["Chromsome", "Position", "EffectAllele", "NonEffectAllele", "Beta", "SE", "Pval"])
t.columns = ["CHR", "BP", "EA", "OA", "B2", "S2", "P2"]
t = t[t.CHR.astype(str).isin([str(c) for c in range(1, 23)])].astype({"CHR": int})
out = []
for _, r in F.iterrows():
    c, p = map(int, r.locus.split(":"))
    x = b[(b.CHR == c) & (b.POS38 == p) & (b.A1 == r.A1) & (b.A2 == r.A2)].iloc[0]
    off = int(h.loc[x.HM3_SNP, "BP"] - h.loc[x.HM3_SNP, "POS38"]); bp19 = p + off
    gg = g[(g.CHR == c) & (g.POS == p) & (g.A1 == r.A1) & (g.A2 == r.A2)].iloc[0]
    tt = t[(t.CHR == c) & (t.BP == bp19) & (((t.EA == r.A1) & (t.OA == r.A2)) | ((t.EA == r.A2) & (t.OA == r.A1)))]
    reg = t[(t.CHR == c) & ((t.BP - bp19).abs() < 1e5)]
    row = dict(final_tier=r.final_tier, locus=r.locus, gene=r.nearest_gene, beta_T1D=round(gg.BETA, 4), P_T1D=r.T1D_P,
               T2D_regional_minP=reg.P2.min() if len(reg) else np.nan)
    if len(tt):
        k = tt.iloc[0]; s = 1 if k.EA == r.A1 else -1
        bt2 = s * k.B2; row.update(beta_T2D=round(bt2, 4), P_T2D=k.P2, ratio=round(gg.BETA / bt2, 2))
        same = np.sign(bt2) == np.sign(gg.BETA)
        row["verdict"] = ("No T2D association" if k.P2 > 0.01 else
                          "Consistent with misclassification" if same and abs(gg.BETA / bt2) <= 0.2 else
                          "Opposite T2D effect: not misclassification" if not same else
                          "T1D effect much larger than T2D: not misclassification" if abs(gg.BETA / bt2) > 0.5 else "Partly explained")
    else:
        row["verdict"] = "Variant absent from T2D GWAS"
    out.append(row)
O = pd.DataFrame(out); O.to_csv(f"{R}/results/model/new_loci_T2D_contamination_{lab}.tsv", sep="\t", index=False)
pd.set_option("display.width", 200); print(O.sort_values("final_tier").to_string(index=False))
