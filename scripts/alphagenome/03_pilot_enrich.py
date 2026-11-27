"""Pilot enrichment: AlphaGenome effects of lead SNPs vs matched null SNPs (by tissue group x assay)."""
import glob, sys
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, fisher_exact

W = "./work/alphagenome"
md = pd.read_csv(f"{W}/track_metadata.tsv", sep="\t")
d = pd.concat(pd.read_parquet(f) for f in glob.glob(f"{W}/pilot/batch*.parquet"))

imm = ["GM12878", "spleen", "thymus", "lymph node", "blood", "venous blood", "umbilical cord blood",
       "peripheral blood mononuclear cell", "lymphoblast", "mast cell"]
b = md.biosample_name.astype(str)
is_imm = b.isin(imm) | b.str.contains(r"T cell|T-cell|B cell|natural killer|monocyte|dendritic|macrophage", case=False)
is_pan = b.str.contains(r"pancrea|islet", case=False)
md["cat"] = np.where(is_imm, "immune", np.where(is_pan, "pancreas", "other"))
d = d.merge(md[["output_type", "name", "cat"]].rename(columns={"name": "track_name"}),
            on=["output_type", "track_name"], how="left")
print("rows without track metadata:", d["cat"].isna().mean().round(4))
d["cat"] = d["cat"].fillna("other")
d["aq"] = d.quantile_score.abs()

v = pd.read_csv(f"{W}/pilot_variants.tsv", sep="\t", keep_default_na=False)
v["vid"] = v.CHR.astype(str) + ":" + v.POS.astype(str)
d["vid"] = d.variant_id.str.replace("chr", "").str.split(":").str[:2].str.join(":")
d = d.merge(v[["vid", "group"]], on="vid")

s = d.groupby(["vid", "group", "output_type", "cat"]).aq.max().reset_index()
rows = []
for (ot, cat), x in s.groupby(["output_type", "cat"]):
    L, N = x[x.group == "lead"].aq, x[x.group == "null"].aq
    a, c = (L > 0.99).sum(), (N > 0.99).sum()
    orr, pf = fisher_exact([[a, len(L) - a], [c, len(N) - c]])
    rows.append(dict(assay=ot, cat=cat, n_lead=len(L), n_null=len(N),
                     med_lead=L.median(), med_null=N.median(), p_wilcox=mannwhitneyu(L, N).pvalue,
                     top1pct_lead=a / len(L), top1pct_null=c / len(N), OR=orr, p_fisher=pf))
r = pd.DataFrame(rows).sort_values(["assay", "cat"])
pd.set_option("display.width", 200)
print(r.round(4).to_string(index=False))
r.to_csv("./results/alphagenome_pilot_enrichment.tsv", sep="\t", index=False)

# Tissue specificity: immune effect minus other-tissue effect for the same SNP
w = s.pivot_table(index=["vid", "group", "output_type"], columns="cat", values="aq").reset_index()
w["imm_minus_other"] = w.immune - w.other
print("\nImmune specificity (immune - other), lead vs null:")
for ot, x in w.groupby("output_type"):
    L, N = x[x.group == "lead"].imm_minus_other.dropna(), x[x.group == "null"].imm_minus_other.dropna()
    print(f"{ot:13s} lead {L.mean():+.3f}  null {N.mean():+.3f}  p={mannwhitneyu(L, N).pvalue:.3g}")
