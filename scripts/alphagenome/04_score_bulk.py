"""Genome-wide AlphaGenome scoring -> about 20 functional features per SNP (aggregated on the fly; raw tracks are not stored).
SNP selection uses auxiliary traits only (never T1D): |Z| > 3 in any auxiliary trait except acne, plus 20,000 random background SNPs.
Reference bases: batched Ensembl REST queries (GRCh38); AlphaGenome does not check REF, so true reference bases are required.
Features: max |quantile_score| for {DNASE, ATAC, CAGE, CHIP_HISTONE, RNA_SEQ} x {immune, pancreas, other},
      plus immune - other for each assay. The API key is read only from the environment variable ALPHAGENOME_API_KEY.
Usage: python -I 04_score_bulk.py   (resumable; completed batches are skipped on rerun)
"""
import os, json, time, glob, urllib.request
import numpy as np, pandas as pd
from alphagenome.data import genome
from alphagenome.models.v1 import dna_client, variant_scorers as vs

R = "."; W = f"{R}/work/alphagenome/bulk"; os.makedirs(W, exist_ok=True)
AUX = ["HT_2026", "HT_Sakaue", "RA", "SLE", "CEL", "VIT", "IBD", "PSO", "MS", "PSC", "SSC", "PBC", "JIA", "GRAVES"]

# ---------- 1. Select SNPs ----------
sel_f = f"{W}/selected_snps.tsv"
if not os.path.exists(sel_f):
    d = pd.read_csv(f"{R}/work/model/features_hm3.tsv.gz", sep="\t", usecols=["SNP", "CHR", "POS38", "A1", "A2"] + [f"Z_{t}" for t in AUX])
    m = np.nanmax(np.abs(d[[f"Z_{t}" for t in AUX]].to_numpy()), 1)
    s = d[m > 3]; rest = d[~(m > 3)].sample(20000, random_state=2026)
    s = pd.concat([s.assign(set="aux"), rest.assign(set="random")])[["SNP", "CHR", "POS38", "A1", "A2", "set"]]
    s = s[s.POS38.notna()].astype({"POS38": int}).sort_values(["CHR", "POS38"]).reset_index(drop=True)
    s.to_csv(sel_f, sep="\t", index=False)
s = pd.read_csv(sel_f, sep="\t"); print("SNPs to score:", len(s), s.set.value_counts().to_dict(), flush=True)

# ---------- 2. Reference bases (Ensembl, 50 regions per request) ----------
ref_f = f"{W}/ref_hg38.tsv"
ref = pd.read_csv(ref_f, sep="\t").set_index("key").ref.to_dict() if os.path.exists(ref_f) else {}
todo = [f"{c}:{p}" for c, p in zip(s.CHR, s.POS38) if f"{c}:{p}" not in ref]
for i in range(0, len(todo), 50):
    q = [f"{k.split(':')[0]}:{k.split(':')[1]}..{k.split(':')[1]}:1" for k in todo[i:i + 50]]
    req = urllib.request.Request("https://rest.ensembl.org/sequence/region/human", method="POST",
                                 data=json.dumps({"regions": q, "coord_system_version": "GRCh38"}).encode(),
                                 headers={"Content-Type": "application/json", "Accept": "application/json"})
    for tries in range(5):
        try: res = json.load(urllib.request.urlopen(req, timeout=120)); break
        except Exception: time.sleep(5 * (tries + 1))
    for r in res: c, p = r["query"].split(":")[0], r["query"].split(":")[1].split("..")[0]; ref[f"{c}:{p}"] = r["seq"].upper()
    if i % 5000 == 0:
        pd.DataFrame({"key": list(ref), "ref": list(ref.values())}).to_csv(ref_f, sep="\t", index=False); print("ref", len(ref), flush=True)
    time.sleep(0.08)
pd.DataFrame({"key": list(ref), "ref": list(ref.values())}).to_csv(ref_f, sep="\t", index=False)
s["REF"] = [ref.get(f"{c}:{p}") for c, p in zip(s.CHR, s.POS38)]
s["ALT"] = [b if r == a else (a if r == b else None) for r, a, b in zip(s.REF, s.A1, s.A2)]
print("REF mismatch (skipped):", int(s.ALT.isna().sum()), flush=True); s = s[s.ALT.notna()].reset_index(drop=True)

# ---------- 3. Track classification ----------
md = pd.read_csv(f"{R}/work/alphagenome/track_metadata.tsv", sep="\t")
b = md.biosample_name.astype(str)
imm = b.isin(["GM12878", "spleen", "thymus", "lymph node", "blood", "venous blood", "umbilical cord blood",
              "peripheral blood mononuclear cell", "lymphoblast", "mast cell"]) | \
      b.str.contains(r"T cell|T-cell|B cell|natural killer|monocyte|dendritic|macrophage", case=False)
md["cat"] = np.where(imm, "immune", np.where(b.str.contains(r"pancrea|islet", case=False), "pancreas", "other"))
CAT = dict(zip(zip(md.output_type, md.name), md.cat))
OT = ["DNASE", "ATAC", "CAGE", "CHIP_HISTONE", "RNA_SEQ"]

# ---------- 4. Scoring ----------
model = dna_client.create(os.environ["ALPHAGENOME_API_KEY"])
scorers = [vs.RECOMMENDED_VARIANT_SCORERS[k] for k in OT]
L = dna_client.SEQUENCE_LENGTH_1MB
done = {os.path.basename(f) for f in glob.glob(f"{W}/feat_*.parquet")}
B = 50; t0 = time.time(); nd = 0
for i in range(0, len(s), B):
    tag = f"feat_{i:06d}.parquet"
    if tag in done: continue
    x = s.iloc[i:i + B]
    vars_ = [genome.Variant(f"chr{c}", int(p), r, a) for c, p, r, a in zip(x.CHR, x.POS38, x.REF, x.ALT)]
    for tries in range(5):
        try:
            res = model.score_variants([v.reference_interval.resize(L) for v in vars_], vars_, scorers, progress_bar=False); break
        except Exception as e:
            print("retry", i, repr(e)[:120], flush=True); time.sleep(30 * (tries + 1))
    else:
        print("FAILED batch", i, flush=True); continue
    rows = []
    for snp, per in zip(x.SNP, res):                    # per: AnnData for each scorer
        f = {"SNP": snp}
        for ot, ad in zip(OT, per):
            q = np.abs(np.asarray(ad.X, dtype=np.float32))  # genes x tracks or 1 x tracks (quantile scores are in layers)
            if "quantiles" in ad.layers: q = np.abs(np.asarray(ad.layers["quantiles"], dtype=np.float32))
            names = ad.var["name"].astype(str).to_numpy()
            cats = np.array([CAT.get((ot, n), "other") for n in names])
            for cat in ["immune", "pancreas", "other"]:
                k = cats == cat
                f[f"AG_{ot}_{cat}"] = float(np.nanmax(q[:, k])) if k.any() and q.size else np.nan
            f[f"AG_{ot}_imm_minus_other"] = f[f"AG_{ot}_immune"] - f[f"AG_{ot}_other"]
        rows.append(f)
    pd.DataFrame(rows).to_parquet(f"{W}/{tag}"); nd += len(x)
    if (i // B) % 20 == 0:
        el = time.time() - t0; print(f"{i + len(x)}/{len(s)} | {nd / el:.2f} SNP/s | about {(len(s) - i) / max(nd / el, 1e-9) / 3600:.1f} h left", flush=True)
print("DONE", flush=True)
