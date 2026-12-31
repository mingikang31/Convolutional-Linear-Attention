#!/usr/bin/env bash
# 12 - Seeds 1 and 2 of 11's FLICK runs on Moving MNIST and Spleen, the tasks where mha / mhla / cla have three seeds.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
source "$HERE3D/experiments/flick_configs.sh"

CONFIGS=()
for s in 1 2; do
  for n in "${FLICK_NAMES[@]}"; do CONFIGS+=("mmnist|${n}_s$s|${FLICK_FLAGS[$n]} --seed $s"); done
  for n in "${FLICK_NAMES[@]}"; do
    CONFIGS+=("spleen|unetr_p8_${n}_s$s|--model unetr --patch-size 8 ${FLICK_FLAGS[$n]} --seed $s")
  done
done

run_group 12_flick_seeds "FLICK, seeds 1 and 2 (Moving MNIST 2x4x4, Spleen UNETR p8)" "${CONFIGS[@]}"
