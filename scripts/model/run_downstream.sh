#!/bin/sh
# Rerun the new-locus validation pipeline for one prior label (window-based loci).
set -e
cd "$(dirname "$0")/../.."
L=$1; P="python -I -X utf8"
$P scripts/model/20_annotate_new_loci.py $L
$P scripts/model/21_conditional.py $L
$P scripts/model/26_finalize_new_loci.py $L pre
$P scripts/model/22_t2d_contamination.py $L
$P scripts/model/26_finalize_new_loci.py $L mid
$P scripts/model/23_multiancestry_replication.py $L
$P scripts/model/26_finalize_new_loci.py $L post
