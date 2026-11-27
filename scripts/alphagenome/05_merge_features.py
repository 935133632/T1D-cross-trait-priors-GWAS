"""Merge the per-batch AlphaGenome feature files written by 04_score_bulk.py into one table.
Output: work/alphagenome/ag_features.tsv.gz (SNP, AG_* features, AG_has = 1 for scored variants)
"""
import glob, pandas as pd
R = "."
ag = pd.concat(pd.read_parquet(f) for f in glob.glob(f"{R}/work/alphagenome/bulk/feat_*.parquet")).drop_duplicates("SNP")
ag["AG_has"] = 1.0
ag.to_csv(f"{R}/work/alphagenome/ag_features.tsv.gz", sep="	", index=False)
sel = pd.read_csv(f"{R}/work/alphagenome/bulk/selected_snps.tsv", sep="	")
print("scored", len(ag), "of", len(sel))
