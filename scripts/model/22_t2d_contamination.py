"""新位点的 T2D 误分类检查（T2DGGI EUR，Suzuki 2024 Nature；hg19；含 MVP——只用于判别，不进模型）。
若 T1D 病例中混有比例 f 的 T2D，仅靠误分类产生的 T1D 效应 ≈ f·β_T2D（同向）。
判断：ratio = β_T1D / β_T2D。同向且 |ratio| ≤ 0.2 → 误分类可解释（存疑）；
      反向，或 |ratio| > 0.5，或 T2D 在 lead 处 P > 0.01 → 不能用误分类解释。
坐标：用最近 HM3 SNP 的 hg19−hg38 偏移把 lead 换到 hg19，再按等位基因精确匹配。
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
        row["verdict"] = ("T2D 不显著" if k.P2 > 0.01 else
                          "误分类可解释" if same and abs(gg.BETA / bt2) <= 0.2 else
                          "反向：非误分类" if not same else
                          "T1D 效应远大于 T2D：非误分类" if abs(gg.BETA / bt2) > 0.5 else "部分可解释")
    else:
        row["verdict"] = "T2D 中无此变异"
    out.append(row)
O = pd.DataFrame(out); O.to_csv(f"{R}/results/model/new_loci_T2D_contamination_{lab}.tsv", sep="\t", index=False)
pd.set_option("display.width", 200); print(O.sort_values("final_tier").to_string(index=False))
