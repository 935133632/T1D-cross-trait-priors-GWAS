"""Glue steps of the new-locus validation pipeline (formerly run ad hoc), for one prior label.
Order:  20_annotate -> 21_conditional -> 26 pre -> 22_t2d_contamination -> 26 mid -> 23_multiancestry -> 26 post
  pre : GWAS Catalog T2D lookup (±500 kb) and merge annotation + conditional + lookup -> new_loci_final_<lab>.tsv
  mid : add T2DGGI effect and misclassification verdict to new_loci_final_<lab>.tsv
  post: MVP EUR effects corrected for T2D contamination, beta_MVP - f * beta_T2D (f = 0.71 from TCF7L2)
        -> new_loci_MVP_T2Dcorrected_<lab>.tsv
Usage: python -I -X utf8 26_finalize_new_loci.py <label> <pre|mid|post>
"""
import sys, numpy as np, pandas as pd
from scipy.stats import norm, binomtest
R = "."; lab, step = sys.argv[1], sys.argv[2]
M = f"{R}/results/model"

if step == "pre":
    A = pd.read_csv(f"{M}/new_loci_annotated_{lab}.tsv", sep="\t")
    t = pd.read_csv(f"{R}/work/model/gwascat_T2D_associations.tsv", sep="\t"); t = t[t["loc"].astype(str).str.contains(":")]
    t[["CHR", "POS"]] = t["loc"].str.split(":", expand=True); t = t[t.CHR.str.fullmatch(r"\d+")].astype({"CHR": int, "POS": int})
    out = []
    for _, r in A.iterrows():
        c, p = map(int, r.locus.split(":"))
        k = t[(t.CHR == c) & ((t.POS - p).abs() < 5e5)]; k100 = k[(k.POS - p).abs() < 1e5]
        out.append(dict(tier=r.tier, locus=r.locus, gene=r.nearest_gene, T2D_n500kb=len(k), T2D_n100kb=len(k100),
                        T2D_minP=k.p.min() if len(k) else np.nan,
                        T2D_genes=";".join(sorted(set(";".join(k.genes.astype(str)).split(";")) - {"", "nan"}))[:50],
                        nearest_T2D_kb=round((k.POS - p).abs().min() / 1e3) if len(k) else np.nan))
    T = pd.DataFrame(out); T.to_csv(f"{M}/new_loci_T2D_lookup_{lab}.tsv", sep="\t", index=False)
    C = pd.read_csv(f"{M}/new_loci_conditional_{lab}.tsv", sep="\t")[["locus", "max_r2", "known_lead", "z_cond", "P_cond"]]
    F = A.merge(C, on="locus").merge(T[["locus", "T2D_n100kb", "nearest_T2D_kb", "T2D_minP"]], on="locus")
    F["T2D_flag"] = F.T2D_n100kb > 0
    F["final_tier"] = F.tier.where(~F.T2D_flag, F.tier + "(T2D?)")
    F.to_csv(f"{M}/new_loci_final_{lab}.tsv", sep="\t", index=False)
    print(lab, "new loci:", len(F), "| max r2 with known:", F.max_r2.max())

elif step == "mid":
    F = pd.read_csv(f"{M}/new_loci_final_{lab}.tsv", sep="\t")
    T = pd.read_csv(f"{M}/new_loci_T2D_contamination_{lab}.tsv", sep="\t")
    F = F.drop(columns=[c for c in ["beta_T2D", "P_T2D", "ratio", "verdict"] if c in F]).merge(
        T[["locus", "beta_T2D", "P_T2D", "ratio", "verdict"]], on="locus")
    F["final_tier"] = F.tier + F.verdict.map(lambda v: "" if v in ("No T2D association", "Variant absent from T2D GWAS") else "(shared with T2D)")
    F.to_csv(f"{M}/new_loci_final_{lab}.tsv", sep="\t", index=False)
    print(lab, "verdicts:", F.verdict.value_counts().to_dict())

elif step == "post":
    f = 0.71
    A = pd.read_csv(f"{M}/new_loci_final_{lab}.tsv", sep="\t")
    C = pd.read_csv(f"{M}/new_loci_T2D_contamination_{lab}.tsv", sep="\t")[["locus", "beta_T1D"]]
    Q = pd.read_csv(f"{R}/work/std/EUR_MVP.tsv.gz", sep="\t", usecols=["CHR", "POS", "A1", "A2", "BETA", "SE"], dtype={"CHR": str})
    X = pd.read_csv(f"{M}/new_loci_multiancestry_{lab}.tsv", sep="\t")[["locus", "Z_CLIN", "rep"]]
    rows = []
    for _, r in A.merge(C, on="locus").merge(X, on="locus").iterrows():
        c, p = r.locus.split(":"); m = Q[(Q.CHR == c) & (Q.POS == int(p))]
        m = m[((m.A1 == r.A1) & (m.A2 == r.A2)) | ((m.A1 == r.A2) & (m.A2 == r.A1))]
        if not len(m): continue
        m = m.iloc[0]; bm = m.BETA if m.A1 == r.A1 else -m.BETA
        bt2 = r.beta_T2D if pd.notna(r.beta_T2D) else 0.0
        z = (bm - f * bt2) / m.SE
        rows.append(dict(tier=r.final_tier, locus=r.locus, gene=r.nearest_gene, beta_T1D=r.beta_T1D, beta_MVP=round(bm, 4),
                         beta_T2D=round(bt2, 4), MVP_Z_raw=round(bm / m.SE, 2), MVP_Z_T2Dcorr=round(z, 2),
                         P_corr=2 * norm.sf(abs(z)), same_dir=np.sign(z) == np.sign(r.beta_T1D), Z_CLIN=round(r.Z_CLIN, 2), rep_raw=r.rep))
    D = pd.DataFrame(rows).sort_values("P_corr")
    D["rep_corr"] = np.select([D.same_dir & (D.P_corr < 0.05 / len(D)), D.same_dir & (D.P_corr < 0.05), D.same_dir],
                              ["Bonferroni", "nominal", "same_dir"], "opposite")
    D.to_csv(f"{M}/new_loci_MVP_T2Dcorrected_{lab}.tsv", sep="\t", index=False)
    s = int(D.same_dir.sum()); print(lab, f"T2D-corrected MVP same direction: {s}/{len(D)}, P = {binomtest(s, len(D), 0.5).pvalue:.4f}")
    print(D[["locus", "gene", "MVP_Z_raw", "MVP_Z_T2Dcorr", "P_corr", "Z_CLIN", "rep_corr"]].head(8).to_string(index=False))
