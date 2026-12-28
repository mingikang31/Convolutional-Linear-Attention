#!/usr/bin/env bash
# 08 - Seeds 1 and 2 of Spleen UNETR p8 (seed 0 is in 04). The train / val / test split is fixed.
# Mean and std: experiments/seeds.py
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

T=spleen
U="--model unetr --patch-size 8"
CONFIGS=()
for s in 1 2; do
  for a in mha mhla cla; do CONFIGS+=("$T|unetr_p8_${a}_s$s|$U --attention $a --seed $s"); done
done

run_group 08_seeds_spleen "Seeds 1 and 2 (Spleen UNETR p8)" "${CONFIGS[@]}"
