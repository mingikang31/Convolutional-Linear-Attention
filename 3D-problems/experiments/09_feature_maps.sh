#!/usr/bin/env bash
# 09 - Which feature map is best for linear attention? elu / relu / softmax / focused / performer (Module/feature_maps.py)
#   Moving MNIST 2x4x4:   CLA, MHLA, and CLA with the 3x3x3 local branch
#   Hippocampus UNETR p8: CLA, MHLA
# CLA and MHLA compute the same function from differently drawn weights, so for each map the pair also shows the
# run-to-run noise. Runs that exist already (01, 03, 05) are skipped.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

V=mmnist
H=hippocampus
P="--model unetr --patch-size 8"
CONFIGS=()
for a in cla mhla; do
  CONFIGS+=("$V|$a|--attention $a")
  for f in relu softmax focused performer; do CONFIGS+=("$V|${a}_$f|--attention $a --attn-feature-map $f"); done
done
for a in cla mhla; do
  CONFIGS+=("$H|unetr_p8_$a|$P --attention $a")
  for f in relu softmax focused performer; do
    CONFIGS+=("$H|unetr_p8_${a}_$f|$P --attention $a --attn-feature-map $f")
  done
done
CONFIGS+=("$V|cla_loc3|--attention cla --attn-local-kernel 3")
for f in relu softmax focused performer; do
  CONFIGS+=("$V|cla_loc3_$f|--attention cla --attn-local-kernel 3 --attn-feature-map $f")
done

run_group 09_feature_maps "Feature maps for CLA and MHLA" "${CONFIGS[@]}"
