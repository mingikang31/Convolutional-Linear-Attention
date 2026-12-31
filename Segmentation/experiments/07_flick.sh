#!/usr/bin/env bash
# 07 - FLICK (Module/FLICK_3D.py with 2 dims) with the four configurations of the diffusion and 3D runs:
#   flick_linear     one global summary: FLICK's form of linear attention
#   flick_regional2  2x2 regions, each query reads the summary of its own region
#   flick_conv3      the 3x3 grid of summaries is the weight of a 3x3 conv; K/V pooled to at most 8x8
#   flick_static3    control for flick_conv3: a learned 3x3 conv, no K or V
# In SegFormer-B1 / B2, U-Net (added at the bottleneck; replacing the convs at two levels), and in place of the context
# module of PSPNet and DeepLabV3+. Compare with the mha / mhla / cla runs of scripts 02-04.
# Run alone:  bash experiments/07_flick.sh    (settings: see common.sh)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
source "$SEG_DIR/experiments/flick_configs.sh"

R="--attn-mode replace"
CONFIGS=()
for host in "segformer_b1|segformer-b1|" "segformer_b2|segformer-b2|" "pspnet_rep|pspnet|$R" \
            "deeplabv3plus_rep|deeplabv3plus|$R" "unet|unet|" "unet_rep_lv2|unet|$R --attn-levels 2"; do
  IFS='|' read -r prefix model flags <<< "$host"
  for n in "${FLICK_NAMES[@]}"; do CONFIGS+=("${prefix}_$n|$model|$flags ${FLICK_FLAGS[$n]}"); done
done

run_group 07_flick "FLICK, the four diffusion / 3D configurations" "${CONFIGS[@]}"
