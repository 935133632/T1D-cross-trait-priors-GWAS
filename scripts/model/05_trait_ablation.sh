#!/bin/bash
## 性状选择：零样本 (ZS) XGBoost，6 折染色体分组，300 棵树
## 1) 递增：基础 13 个 -> +JIA/GRAVES -> +血细胞；2) 从全集逐组剔除（leave-one-group-out）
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
