"""Fig. 1 steps 2 and 4: joint analysis and an evidence-graded, cross-ancestry catalogue of all genome-wide significant loci
of a prior (default: main zero-shot prior AGF_ZS).

Independent replication set R* (cohorts absent from the discovery GWAS whose T1D definition can be trusted or corrected):
  MVP EUR, corrected for T2D contamination: beta_MVP - f * beta_T2D, SE^2 = SE_MVP^2 + f^2 SE_T2D^2 (f = 0.71, T2DGGI EUR);
  T1DGC AFR, T1DGC HIS, BioBank Japan (clinically ascertained).
MVP AFR and HIS are EHR-defined like MVP EUR but no ancestry-matched T2D GWAS is available to correct them, so they are left out.
Joint analysis: fixed-effect IVW of the discovery GWAS and R*.
Evidence grade (per locus, using R*): A = same direction and P < 0.05; B = same direction, P >= 0.05; C = opposite or no data.
Output: results/model/locus_catalogue_<label>.tsv
Usage: python -I -X utf8 29_joint_catalogue.py [label=AGF_ZS]
"""
import sys, numpy as np, pandas as pd
from scipy.stats import norm, binomtest
R = "."; LAB = sys.argv[1] if len(sys.argv) > 1 else "AGF_ZS"; F_T2D = 0.71
key = lambda c, p, a, b: f"{c}:{p}:" + ":".join(sorted([a, b]))

L = pd.read_csv(f"{R}/results/model/loci_window_{LAB}.tsv", sep="\t")[["CHR", "POS38", "A1", "A2", "T1D_P", "v", "known", "n_signals"]]
base = pd.read_csv(f"{R}/work/model/fullsnp_base.tsv.gz", sep="\t", usecols=["CHR", "POS38", "A1", "A2", "HM3_SNP"])
L = L.merge(base, on=["CHR", "POS38", "A1", "A2"], how="left")
L["k"] = [key(c, p, a, b) for c, p, a, b in zip(L.CHR, L.POS38, L.A1, L.A2)]; K = set(L.k)

def load(path, cols, rename, chrcol="CHR", poscol="POS"):
    x = pd.read_csv(path, sep="\t", usecols=cols, dtype={chrcol: str}).rename(columns=rename)
    x = x[x.CHR.isin([str(c) for c in range(1, 23)])]
    x["k"] = [key(c, p, a, b) for c, p, a, b in zip(x.CHR, x.POS, x.A1, x.A2)]
    return x[x.k.isin(K) & (x.SE > 0)].drop_duplicates("k").set_index("k")
def aligned(x):
    x = x.reindex(L.k); s = np.where(x.A1.to_numpy() == L.A1.to_numpy(), 1, -1)
    return s * x.BETA.to_numpy(), x.SE.to_numpy()

g = load(f"{R}/work/std/EUR_GWAS.tsv.gz", ["CHR", "POS", "A1", "A2", "BETA", "SE"], {}); bD, sD = aligned(g)
coh = {c: aligned(load(f"{R}/work/std/{c}.tsv.gz", ["CHR", "POS", "A1", "A2", "BETA", "SE"], {}))
       for c in ["EUR_MVP", "AFR_T1DGC", "HIS_T1DGC", "ASN_BBJ"]}

# T2DGGI EUR (GRCh37): lift each lead with the local hg19-hg38 offset of its HapMap3 proxy
h = pd.read_csv(f"{R}/work/model/features_hm3.tsv.gz", sep="\t", usecols=["SNP", "BP", "POS38"]).set_index("SNP")
t = pd.read_csv("resources/T2DGGI_EUR/EUR_Metal_LDSC-CORR_Neff.v2.txt", sep="\t",
                usecols=["Chromsome", "Position", "EffectAllele", "NonEffectAllele", "Beta", "SE"])
t.columns = ["CHR", "BP", "EA", "OA", "B2", "S2"]; t = t[t.CHR.astype(str).isin([str(c) for c in range(1, 23)])].astype({"CHR": int})
bT, sT = np.zeros(len(L)), np.zeros(len(L))
for i, r in L.iterrows():
    if pd.isna(r.HM3_SNP) or r.HM3_SNP not in h.index: continue
    bp19 = r.POS38 + int(h.loc[r.HM3_SNP, "BP"] - h.loc[r.HM3_SNP, "POS38"])
    m = t[(t.CHR == r.CHR) & (t.BP == bp19) & (((t.EA == r.A1) & (t.OA == r.A2)) | ((t.EA == r.A2) & (t.OA == r.A1)))]
    if len(m): bT[i] = (1 if m.EA.iloc[0] == r.A1 else -1) * m.B2.iloc[0]; sT[i] = m.S2.iloc[0]
bM, sM = coh["EUR_MVP"]; coh["EUR_MVP"] = (bM - F_T2D * bT, np.sqrt(sM ** 2 + (F_T2D * sT) ** 2))

def ivw(parts):
    num = np.zeros(len(L)); den = np.zeros(len(L)); n = np.zeros(len(L), int)
    for b, s in parts:
        ok = np.isfinite(b) & np.isfinite(s) & (s > 0)
        num += np.where(ok, b / np.where(ok, s, 1) ** 2, 0); den += np.where(ok, 1 / np.where(ok, s, 1) ** 2, 0); n += ok
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / np.sqrt(den), n
sign = np.sign(bD)
L["rep_Z"], L["rep_ncoh"] = ivw(coh.values()); L["rep_Z"] *= sign          # aligned to the discovery risk allele
L["rep_P"] = 2 * norm.sf(np.abs(L.rep_Z))
for a, c in [("EUR", "EUR_MVP"), ("AFR", "AFR_T1DGC"), ("HIS", "HIS_T1DGC"), ("ASN", "ASN_BBJ")]:
    L[f"Z_{a}"] = sign * coh[c][0] / coh[c][1]
L["n_anc_same"] = (L[["Z_EUR", "Z_AFR", "Z_HIS", "Z_ASN"]] > 0).sum(axis=1)
L["n_anc_data"] = L[["Z_EUR", "Z_AFR", "Z_HIS", "Z_ASN"]].notna().sum(axis=1)
jz, _ = ivw([(bD, sD)] + list(coh.values())); L["joint_P"] = 2 * norm.sf(np.abs(jz)); L["joint_GWS"] = L.joint_P < 5e-8
L["grade"] = np.select([(L.rep_Z > 0) & (L.rep_P < 0.05), L.rep_Z > 0], ["A", "B"], "C")
L["status"] = np.where(L.known, "known", "new")
L.drop(columns=["k"]).to_csv(f"{R}/results/model/locus_catalogue_{LAB}.tsv", sep="\t", index=False)

for st in ["known", "new"]:
    d = L[L.status == st]; s = int((d.rep_Z > 0).sum()); n = int(d.rep_Z.notna().sum())
    print(f"{LAB} {st}: {len(d)} loci | grades {d.grade.value_counts().to_dict()} | same direction {s}/{n} "
          f"(P = {binomtest(s, n, 0.5).pvalue:.2g}) | joint P < 5e-8: {int(d.joint_GWS.sum())} | "
          f"same direction in >= 3 ancestries: {int((d.n_anc_same >= 3).sum())}")
print(L[L.status == "new"].sort_values("rep_P")[["CHR", "POS38", "T1D_P", "rep_Z", "rep_P", "joint_P", "Z_EUR", "Z_AFR", "Z_HIS", "Z_ASN", "grade"]].head(8).round(4).to_string(index=False))
