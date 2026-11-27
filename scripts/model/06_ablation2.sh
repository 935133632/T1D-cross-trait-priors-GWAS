#!/bin/bash
## Revised trait ablation: MAX features use only traits with |rg| >= 0.1; blood-cell counts as inputs only, not training targets
cd "$(dirname "$0")/../.."
PY="python -I scripts/model/03_xgb_multitask.py"
export MT_FOLDS=6 MT_SETTINGS=ZS MT_NROUND=300 PYTHONIOENCODING=utf-8
BASE="HT_2026,HT_Sakaue,RA,SLE,CEL,VIT,IBD,PSO,MS,ACNE,PSC,SSC,PBC"; AI="JIA,GRAVES"; BC="LYMPH,NEUT,EOS,BASO,MONO,WBC"
run() { MT_AUX="$2" MT_TASKS="$3" MT_TAG="_abl2_$1" $PY > logs/abl2_$1.log 2>&1; echo "$1 $(tr -d '\n ' < results/model/xgb_multitask_auc_abl2_$1.json)"; }
run base13 "$BASE" "$BASE"
run plus_ai "$BASE,$AI" "$BASE,$AI"
run plus_ai_bcinput "$BASE,$AI,$BC" "$BASE,$AI"
run base13_bcinput "$BASE,$BC" "$BASE"
