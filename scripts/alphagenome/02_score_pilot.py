"""AlphaGenome pilot scoring. The API key is read only from the environment variable ALPHAGENOME_API_KEY and is never written to disk.
Usage: python -I 02_score_pilot.py <pilot_variants.tsv> <out_dir> [n_max]
"""
import os, sys, json, time, urllib.request
import pandas as pd
from alphagenome.data import genome
from alphagenome.models.v1 import dna_client, variant_scorers as vs

inp, out = sys.argv[1], sys.argv[2]
nmax = int(sys.argv[3]) if len(sys.argv) > 3 else None
os.makedirs(out, exist_ok=True)
v = pd.read_csv(inp, sep="\t", keep_default_na=False)
if nmax: v = v.groupby("group").head(nmax)

# hg38 reference bases (public UCSC API, only coordinates are sent), cached
ref_f = os.path.join(out, "ref_hg38.tsv")
cache = pd.read_csv(ref_f, sep="\t").set_index("key")["ref"].to_dict() if os.path.exists(ref_f) else {}
def ref_base(c, p):
    k = f"{c}:{p}"
    if k not in cache:
        u = f"https://api.genome.ucsc.edu/getData/sequence?genome=hg38;chrom=chr{c};start={p-1};end={p}"
        cache[k] = json.load(urllib.request.urlopen(u, timeout=60))["dna"].upper(); time.sleep(0.1)
    return cache[k]
refs = [ref_base(c, p) for c, p in zip(v.CHR, v.POS)]
pd.DataFrame({"key": list(cache), "ref": list(cache.values())}).to_csv(ref_f, sep="\t", index=False)
v["REF"] = refs
v["ALT"] = [a2 if r == a1 else (a1 if r == a2 else None) for r, a1, a2 in zip(v.REF, v.A1, v.A2)]
bad = v.ALT.isna()
print("REF mismatch (dropped):", int(bad.sum())); v = v[~bad].reset_index(drop=True)

model = dna_client.create(os.environ["ALPHAGENOME_API_KEY"])
L = dna_client.SEQUENCE_LENGTH_1MB
scorers = [vs.RECOMMENDED_VARIANT_SCORERS[k] for k in
           ["DNASE", "ATAC", "CHIP_HISTONE", "CAGE", "RNA_SEQ", "SPLICE_SITE_USAGE"]]
variants = [genome.Variant(f"chr{c}", int(p), r, a, name=f"{g}|{c}:{p}")
            for c, p, r, a, g in zip(v.CHR, v.POS, v.REF, v.ALT, v.group)]
intervals = [x.reference_interval.resize(L) for x in variants]

done = {f.split(".")[0] for f in os.listdir(out) if f.endswith(".parquet")}
B = 20
for i in range(0, len(variants), B):
    tag = f"batch{i:05d}"
    if tag in done: continue
    res = model.score_variants(intervals[i:i+B], variants[i:i+B], scorers, progress_bar=False)
    df = vs.tidy_scores(res, include_extended_metadata=False)
    for c in df.columns[df.dtypes == object]: df[c] = df[c].astype(str)
    df.to_parquet(os.path.join(out, tag + ".parquet"))
    print(tag, len(df), flush=True)
