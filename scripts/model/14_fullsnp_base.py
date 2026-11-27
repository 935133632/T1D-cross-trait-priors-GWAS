"""全 SNP 版本的基础表：McGrail EUR 全部变异（MAF>0.01，常染色体，去 MHC），
每个变异挂到最近的 HM3 SNP（取其先验），并按位置 + 等位基因对齐 MVP EUR 与 1000G hg38 参考（用于 clump）。
输出 work/model/fullsnp_base.tsv.gz
"""
import numpy as np, pandas as pd
R = "."
g = pd.read_csv(f"{R}/work/std/EUR_GWAS.tsv.gz", sep="\t", usecols=["CHR", "POS", "A1", "A2", "BETA", "SE", "EAF", "P"])
g = g[g.CHR.astype(str).isin([str(c) for c in range(1, 23)])].astype({"CHR": int})
g = g[(np.minimum(g.EAF, 1 - g.EAF) > 0.01) & (g.SE > 0) & (g.P > 0)]
g = g[~((g.CHR == 6) & (g.POS > 25e6) & (g.POS < 34e6))]
g["T1D_Z"] = g.BETA / g.SE; g = g.rename(columns={"POS": "POS38", "P": "T1D_P"}).drop(columns=["BETA", "SE"])
g = g.sort_values(["CHR", "POS38"]).drop_duplicates(["CHR", "POS38", "A1", "A2"]).reset_index(drop=True)
print("McGrail 变异:", len(g), flush=True)

# 最近的 HM3 SNP
h = pd.read_csv(f"{R}/work/model/features_hm3.tsv.gz", sep="\t", usecols=["SNP", "CHR", "POS38"]).dropna()
h = h.astype({"POS38": int}).sort_values(["CHR", "POS38"])
near = np.empty(len(g), dtype=object); dist = np.zeros(len(g))
for c in range(1, 23):
    gi = np.where(g.CHR.to_numpy() == c)[0]; hc = h[h.CHR == c]; hp = hc.POS38.to_numpy()
    k = np.clip(np.searchsorted(hp, g.POS38.to_numpy()[gi]), 1, len(hp) - 1)
    left = np.abs(g.POS38.to_numpy()[gi] - hp[k - 1]) <= np.abs(hp[k] - g.POS38.to_numpy()[gi])
    k = np.where(left, k - 1, k); near[gi] = hc.SNP.to_numpy()[k]; dist[gi] = np.abs(hp[k] - g.POS38.to_numpy()[gi])
g["HM3_SNP"] = near; g["HM3_DIST"] = dist
print("到最近 HM3 SNP 的距离中位数 (bp):", int(np.median(dist)), flush=True)

# MVP EUR 对齐
m = pd.read_csv(f"{R}/work/std/EUR_MVP.tsv.gz", sep="\t", usecols=["CHR", "POS", "A1", "A2", "BETA", "SE", "P"])
m = m[m.CHR.astype(str).isin([str(c) for c in range(1, 23)])].astype({"CHR": int}).rename(columns={"POS": "POS38"})
m["MZ"] = m.BETA / m.SE
x = g[["CHR", "POS38", "A1", "A2"]].reset_index().merge(m[["CHR", "POS38", "A1", "A2", "MZ", "P"]], on=["CHR", "POS38", "A1", "A2"])
y = g[["CHR", "POS38", "A1", "A2"]].reset_index().merge(m[["CHR", "POS38", "A1", "A2", "MZ", "P"]].rename(columns={"A1": "A2", "A2": "A1"}),
                                                       on=["CHR", "POS38", "A1", "A2"]); y["MZ"] = -y.MZ
mm = pd.concat([x, y]).drop_duplicates("index").set_index("index")
g["MVP_Z"] = mm.MZ.reindex(g.index); g["MVP_P"] = mm.P.reindex(g.index)
print("MVP 匹配:", int(g.MVP_Z.notna().sum()), flush=True)

# 1000G hg38 参考的变异 ID（chr_pos_ref_alt，任一等位基因顺序）
b = pd.read_csv("resources/1000G_hg38/1KG.EUR.hg38.bim", sep="\t", header=None, usecols=[0, 1, 3, 4, 5],
                names=["CHR", "ID", "POS38", "B1", "B2"], dtype={"CHR": str})
b = b[b.CHR.isin([str(c) for c in range(1, 23)])].astype({"CHR": int})
k1 = g.reset_index().merge(b, left_on=["CHR", "POS38", "A1", "A2"], right_on=["CHR", "POS38", "B1", "B2"])[["index", "ID"]]
k2 = g.reset_index().merge(b, left_on=["CHR", "POS38", "A1", "A2"], right_on=["CHR", "POS38", "B2", "B1"])[["index", "ID"]]
kk = pd.concat([k1, k2]).drop_duplicates("index").set_index("index")
g["REF_ID"] = kk.ID.reindex(g.index)
print("1000G hg38 匹配:", int(g.REF_ID.notna().sum()), flush=True)
g.to_csv(f"{R}/work/model/fullsnp_base.tsv.gz", sep="\t", index=False)
