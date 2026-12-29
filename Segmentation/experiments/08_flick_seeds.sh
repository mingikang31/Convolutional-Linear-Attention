#!/usr/bin/env bash
# 08 - Seeds 1 and 2 of 07's FLICK runs in SegFormer-B2 and PSPNet, the models where 10 gives mha and cla three seeds.
# Run alone:  bash experiments/08_flick_seeds.sh    (settings: see common.sh)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
source "$SEG_DIR/experiments/flick_configs.sh"

CONFIGS=()
for s in 1 2; do
  for n in "${FLICK_NAMES[@]}"; do
    CONFIGS+=("segformer_b2_${n}_s$s|segformer-b2|${FLICK_FLAGS[$n]} --seed $s")
    CONFIGS+=("pspnet_rep_${n}_s$s|pspnet|--attn-mode replace ${FLICK_FLAGS[$n]} --seed $s")
  done
done

run_group 08_flick_seeds "FLICK, seeds 1 and 2 (SegFormer-B2, PSPNet)" "${CONFIGS[@]}"
