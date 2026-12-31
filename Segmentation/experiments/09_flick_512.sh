#!/usr/bin/env bash
# 09 - FLICK at 512 px, batch 8 (SegFormer-B1), next to 06's mha / mhla / cla. The counterpart of the 3D suite's
# 13_flick_fine: the same model on four times the positions.
# Run alone:  bash experiments/09_flick_512.sh    (settings: see common.sh)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
source "$SEG_DIR/experiments/flick_configs.sh"

CONFIGS=()
for n in "${FLICK_NAMES[@]}"; do
  CONFIGS+=("segformer_b1_${n}_512|segformer-b1|${FLICK_FLAGS[$n]} --image-size 512 --batch-size 8")
done

run_group 09_flick_512 "FLICK at 512 px (SegFormer-B1, batch 8)" "${CONFIGS[@]}"
