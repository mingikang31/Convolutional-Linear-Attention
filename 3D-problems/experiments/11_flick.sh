#!/usr/bin/env bash
# 11 - FLICK (Module/FLICK_3D.py) with the four diffusion configurations, next to MHA / MHLA / CLA (already done, skipped):
#   flick_linear     one global summary: FLICK's form of linear attention
#   flick_regional2  2x2x2 regions, each query reads the summary of its own region
#   flick_conv3      the 3x3x3 grid of summaries is the weight of a 3x3x3 conv; K/V pooled to at most 8 per axis
#   flick_static3    control for flick_conv3: a learned 3x3x3 conv, no K or V
# Moving MNIST 2x4x4 (1,280 tokens), Hippocampus and Spleen UNETR p8.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
source "$HERE3D/experiments/flick_configs.sh"

U="--model unetr --patch-size 8"
CONFIGS=()
for a in mha mhla cla; do CONFIGS+=("mmnist|$a|--attention $a"); done
for n in "${FLICK_NAMES[@]}"; do CONFIGS+=("mmnist|$n|${FLICK_FLAGS[$n]}"); done
for t in spleen hippocampus; do
  for a in mha mhla cla; do CONFIGS+=("$t|unetr_p8_$a|$U --attention $a"); done
  for n in "${FLICK_NAMES[@]}"; do CONFIGS+=("$t|unetr_p8_$n|$U ${FLICK_FLAGS[$n]}"); done
done

run_group 11_flick "FLICK, the four diffusion configurations" "${CONFIGS[@]}"
