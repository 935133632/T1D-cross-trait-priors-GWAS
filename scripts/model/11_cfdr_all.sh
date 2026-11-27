#!/bin/bash
## Stabilized cFDR: one R process per prior (avoids memory build-up), finished priors skipped; then merge v values and count loci
cd "$(dirname "$0")/../.."
RS=Rscript
for x in MT=xgb_multitask_oof_final.tsv.gz:w_MT ZS=xgb_multitask_oof_final.tsv.gz:w_ZS \
         XGB_ST=xgb_multitask_oof_final_st.tsv.gz:w_ST DeepGWAS=nn_oof_mlp.tsv.gz:w_mlp \
         InsightGWAS=nn_oof_tfm.tsv.gz:w_tfm ACNE=xgb_oof_weights.tsv.gz:w_acne_only SHUF=shuf_prior.tsv.gz:w_SHUF; do
  lab=${x%%=*}; f=work/model/cfdr_v_stable_$lab.tsv.gz
  [ -s "$f" ] && { echo "$lab done, skipping"; continue; }
  CFDR_VOUT=cfdr_v_stable_$lab.tsv.gz $RS scripts/model/09_cfdr_eval.R "$x" > logs/cfdr_stable_$lab.log 2>&1 || echo "$lab FAILED"
  grep "artefacts" logs/cfdr_stable_$lab.log
done
python -I - <<'PY'
import pandas as pd, glob
fs = sorted(glob.glob("work/model/cfdr_v_stable_*.tsv.gz")); base = None
for f in fs:
    x = pd.read_csv(f, sep="\t"); vc = [c for c in x if c.startswith("v_")]
    base = x if base is None else base.merge(x[["SNP"] + vc], on="SNP")
base.to_csv("work/model/cfdr_v_stable.tsv.gz", sep="\t", index=False); print("merged", [c for c in base if c.startswith("v_")])
PY
PYTHONIOENCODING=utf-8 python -I scripts/model/10_new_loci.py work/model/cfdr_v_stable.tsv.gz P v_MT v_ZS v_XGB_ST v_DeepGWAS v_InsightGWAS v_ACNE v_SHUF > logs/new_loci_stable.log 2>&1
echo ALL DONE
