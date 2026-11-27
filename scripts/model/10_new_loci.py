"""按 McGrail 2026 的位点定义重新统计 cFDR 新位点，并用 MVP EUR 验证。
位点定义（同原文 Methods）：PLINK 1.9 clump（r2 0.1，10 Mb，1000G EUR）得到独立信号，再把 500 kb 内的信号合并为一个位点。
已知位点（任一命中即为已知，均为 lead ±500 kb，hg38）：
  1) McGrail 本文 GWS 领头变异（我们的 lead_loci 表，含非 HM3）
  2) GWAS Catalog 中所有 T1D 关联 P<5e-8（含原文 10 个“未达显著的已知位点”所在区域）
  strict：2) 用全部研究；noMVP：2) 去掉 MVP PheWAS（Verma 2024，PMID 39024449），因为 MVP 是验证集
用法: python -I 10_new_loci.py <v 文件> <列名...>   （列名 'P' 表示只用 p）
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
    keep = []                                     # 500 kb 内合并为一个位点，保留最显著者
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
    bh = v[np.where(v <= 0.05 * np.arange(1, n + 1) / n)[0].max()]        # BH FDR 5% 对应的阈值
    res = {}
    for lab, thr in [("GWS", 5e-8), ("FDR05", bh)]:
        L = loci(col, thr)
        L.to_csv(f"{R}/results/model/loci_{col}_{lab}.tsv", sep="\t", index=False)
        res[lab] = dict(threshold=float(thr), loci=int(len(L)),
                        new_strict=int((~L.known_strict).sum()), new_noMVP=int((~L.known_noMVP).sum()),
                        MVP_new_strict=rep(L[~L.known_strict]), MVP_new_noMVP=rep(L[~L.known_noMVP]))
    out[col] = res; print(col, json.dumps(res), flush=True)
json.dump(out, open(f"{R}/results/model/new_loci_{os.path.basename(vf).split('.')[0]}.json", "w"), indent=1)
