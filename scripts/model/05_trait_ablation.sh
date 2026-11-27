#!/bin/bash
## Trait selection: zero-shot (ZS) XGBoost, 6 chromosome-group folds, 300 trees
## 1) incremental: base 13 traits -> +JIA/GRAVES -> +blood-cell counts; 2) leave-one-group-out from the full set
cd "$(dirname "$0")/../.."
PY="python -I scripts/model/03_xgb_multitask.py"
export MT_FOLDS=6 MT_SETTINGS=ZS MT_NROUND=300 PYTHONIOENCODING=utf-8
BASE="HT_2026,HT_Sakaue,RA,SLE,CEL,VIT,IBD,PSO,MS,ACNE,PSC,SSC,PBC"
AI="JIA,GRAVES"; BC="LYMPH,NEUT,EOS,BASO,MONO,WBC"
declare -A G=( [thyroid]="HT_2026 HT_Sakaue GRAVES" [arthritis]="RA JIA" [sle_ssc]="SLE SSC"
               [gut_liver]="IBD CEL PSC PBC" [skin]="PSO VIT" [ms]="MS" [blood]="LYMPH NEUT EOS BASO MONO WBC" [acne]="ACNE" )
run() { MT_AUX="$2" MT_TAG="_abl_$1" $PY > logs/abl_$1.log 2>&1; echo "$1 $(grep -A2 '"ZS"' logs/abl_$1.log | grep AUPRC)"; }
run base13 "$BASE"
run plus_ai "$BASE,$AI"
FULL="$BASE,$AI,$BC"
run full "$FULL"
for g in "${!G[@]}"; do
  keep=$(echo "$FULL" | tr ',' '\n' | grep -vxF -f <(echo "${G[$g]}" | tr ' ' '\n') | paste -sd,)
  run "drop_$g" "$keep"
done
