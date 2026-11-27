#!/bin/bash
# Full analysis pipeline, in the order used for the manuscript. Run from the repository root.
# Inputs (not included in this repository; see README): harmonized summary statistics in work/std/ and
# munged LDSC files in work/ldsc/, plus the reference resources in resources/.
set -e
cd "$(dirname "$0")"
PY="python -I -X utf8"; RS="Rscript"
mkdir -p logs work/model work/alphagenome results/model results/ldsc

# 1. Genetic correlation with T1D (one call per auxiliary trait) and the joint rg / intercept matrices
#    Rscript scripts/ldsc/02_rg_trait.R <TRAIT> <prepared_file> <population_prevalence>
$RS scripts/ldsc/03_rg_matrix.R

# 2. Per-variant feature matrix on HapMap3 variants
$RS scripts/model/01_feature_matrix.R

# 3. Functional features
$PY scripts/model/18_findor_prior.py                                   # FINDOR-style S-LDSC prior
$RS scripts/alphagenome/01_pilot_snps.R                                # AlphaGenome pilot (needs ALPHAGENOME_API_KEY)
$PY scripts/alphagenome/02_score_pilot.py work/alphagenome/pilot_variants.tsv work/alphagenome/pilot
$PY scripts/alphagenome/03_pilot_enrich.py
$PY scripts/alphagenome/04_score_bulk.py                               # genome-wide scoring (resumable)
$PY scripts/alphagenome/05_merge_features.py

# 4. Priors (leave-one-chromosome-out, out of fold)
AUX="HT_2026,HT_Sakaue,RA,SLE,CEL,VIT,IBD,PSO,MS,ACNE,PSC,SSC,PBC,JIA,GRAVES"
$PY scripts/model/02_xgb_baseline.py                                   # acne-only control prior
MT_AUX=$AUX MT_SETTINGS=ZS,MT MT_TAG=_final $PY scripts/model/03_xgb_multitask.py
MT_AUX=$AUX MT_SETTINGS=ST    MT_TAG=_final_st $PY scripts/model/03_xgb_multitask.py
MT_AUX=$AUX MT_SETTINGS=ZS,MT MT_TAG=_f   MT_EXTRA="work/model/findor_prior.tsv.gz:w_FINDOR" $PY scripts/model/03_xgb_multitask.py
MT_AUX=$AUX MT_SETTINGS=ZS,MT MT_TAG=_agf MT_EXTRA="work/alphagenome/ag_features.tsv.gz:AG_,work/model/findor_prior.tsv.gz:w_FINDOR" \
  $PY scripts/model/03_xgb_multitask.py                                # PleioBoostGWAS (main = zero-shot, w_ZS)
bash scripts/model/05_trait_ablation.sh                                # trait-group ablations
bash scripts/model/06_ablation2.sh
$PY scripts/model/08_nn_baselines.py mlp 22                            # DeepGWAS-style comparator
$PY scripts/model/08_nn_baselines.py tfm 22                            # InsightGWAS-style comparator
$PY scripts/model/13_mamba_v2.py                                       # PleioMambaGWAS (6 folds, ZS and MT)
$PY scripts/model/30_shuffled_prior.py                                 # shifted-prior negative control
$PY scripts/model/19_mtag.py                                           # MTAG comparator (HapMap3)

# 5. Stabilized flexible cFDR on HapMap3 variants, one R process per prior
bash scripts/model/11_cfdr_all.sh
for x in FINDOR=findor_prior.tsv.gz:w_FINDOR \
         AGF_ZS=xgb_multitask_oof_agf.tsv.gz:w_ZS AGF_MT=xgb_multitask_oof_agf.tsv.gz:w_MT \
         F_ZS=xgb_multitask_oof_f.tsv.gz:w_ZS F_MT=xgb_multitask_oof_f.tsv.gz:w_MT \
         Mamba2_ZS=mamba_oof_v2.tsv.gz:w_mamba2_ZS Mamba2_MT=mamba_oof_v2.tsv.gz:w_mamba2_MT; do
  lab=${x%%=*}; CFDR_VOUT=cfdr_v_stable_$lab.tsv.gz $RS scripts/model/09_cfdr_eval.R "$x" > logs/cfdr_stable_$lab.log 2>&1
done

# 6. Full variant set: base table, v interpolation from the HapMap3 fit, clumping, window-merged loci
$PY scripts/model/14_fullsnp_base.py
$PY scripts/model/17_fullsnp_interp.py ZS=xgb_multitask_oof_final.tsv.gz:w_ZS MT=xgb_multitask_oof_final.tsv.gz:w_MT \
  XGB_ST=xgb_multitask_oof_final_st.tsv.gz:w_ST DeepGWAS=nn_oof_mlp.tsv.gz:w_mlp InsightGWAS=nn_oof_tfm.tsv.gz:w_tfm \
  ACNE=xgb_oof_weights.tsv.gz:w_acne_only SHUF=shuf_prior.tsv.gz:w_SHUF FINDOR=findor_prior.tsv.gz:w_FINDOR \
  AGF_ZS=xgb_multitask_oof_agf.tsv.gz:w_ZS AGF_MT=xgb_multitask_oof_agf.tsv.gz:w_MT \
  F_ZS=xgb_multitask_oof_f.tsv.gz:w_ZS F_MT=xgb_multitask_oof_f.tsv.gz:w_MT \
  Mamba2_ZS=mamba_oof_v2.tsv.gz:w_mamba2_ZS Mamba2_MT=mamba_oof_v2.tsv.gz:w_mamba2_MT
LABELS="P AGF_ZS AGF_MT ZS MT XGB_ST F_ZS DeepGWAS InsightGWAS Mamba2_ZS Mamba2_MT FINDOR ACNE SHUF"
$PY scripts/model/16_fullsnp_loci.py $LABELS                           # PLINK clumping (writes work/model/clump_full/)
$PY scripts/model/25_loci_window.py $LABELS                            # +-500 kb window merging, known vs new

# MTAG (HapMap3 only): new loci from MTAG P values
$PY - <<'PY'
import pandas as pd
b = pd.read_csv("work/model/cfdr_v_stable.tsv.gz", sep="\t", usecols=["SNP", "CHR", "BP", "POS38", "T1D_Z", "T1D_P", "MVP_Z", "MVP_P"])
m = pd.read_csv("work/model/mtag_hm3.tsv.gz", sep="\t"); b = b.merge(m, on="SNP"); b["MTAG"] = b.MTAG_P.clip(lower=1e-20)
b["T1D_Z"] = b.MTAG_Z
b.to_csv("work/model/mtag_eval.tsv.gz", sep="\t", index=False)
PY
$PY scripts/model/10_new_loci.py work/model/mtag_eval.tsv.gz MTAG

# 7. Characterization, T2D contamination, replication and prospective test (main prior and sensitivity)
bash scripts/model/run_downstream.sh AGF_ZS
bash scripts/model/run_downstream.sh AGF_MT

# 8. Joint analysis and evidence-graded locus catalogue
$PY scripts/model/29_joint_catalogue.py AGF_ZS
