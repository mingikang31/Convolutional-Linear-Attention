#!/usr/bin/env bash
# 16 - CLA with a 3x3x3 dynamic kernel and a 3x3x3 local branch (--attn-dynamic-kernel 3 --attn-local-kernel 3),
# and the dynamic kernel alone. The local branch alone is done (cla_loc3 with 3 seeds, fine_cla_loc3,
# hippocampus unetr_p8_cla_loc3) except on Spleen and in the 3D U-Net, which get it here.
# In DiT the 3x3 dynamic kernel was the best CLA change (FID 92.8 -> 44.4): positions are compared by their
# neighborhoods, which lifts the rank limit of linear attention. In 3D the kernel has 27 offsets. A100 benchmark of
# 2026-12-31 (one layer, C = 256, batch 4, bf16 training): at 4,096 positions 14.3 ms and 1.4 GB vs. 3.2 ms and 0.2 GB
# for plain CLA; at 16,384 positions 55 ms and 5.7 GB vs. 11.7 ms and 0.9 GB.
#   Moving MNIST 2x4x4   seeds 0-2
#   Hippocampus          UNETR p8, 3D U-Net replace, seed 0
#   Spleen               UNETR p8 seeds 0-2, 3D U-Net replace seed 0
# Left out: Moving MNIST 1x2x2 (10,240 positions, batch 16, 8 blocks). Scaled from the benchmark, the dynamic kernel
# needs ~14 GB per block there, far more than the A100's 40 GB in total.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

DL="--attention cla --attn-dynamic-kernel 3 --attn-local-kernel 3"
D="--attention cla --attn-dynamic-kernel 3"
L="--attention cla --attn-local-kernel 3"
U="--model unetr --patch-size 8"
R="--model unet3d --attn-mode replace --attn-levels 3"
CONFIGS=()
for s in 0 1 2; do
  sfx=""; [ "$s" = 0 ] || sfx="_s$s"
  CONFIGS+=(
    "mmnist|cla_dyn3_loc3$sfx|$DL --seed $s"
    "mmnist|cla_dyn3$sfx|$D --seed $s"
    "spleen|unetr_p8_cla_dyn3_loc3$sfx|$U $DL --seed $s"
    "spleen|unetr_p8_cla_dyn3$sfx|$U $D --seed $s"
    "spleen|unetr_p8_cla_loc3$sfx|$U $L --seed $s"
  )
done
CONFIGS+=(
  "hippocampus|unetr_p8_cla_dyn3_loc3|$U $DL"
  "hippocampus|unetr_p8_cla_dyn3|$U $D"
)
for t in hippocampus spleen; do
  CONFIGS+=(
    "$t|unet3d_rep_cla_lv3_dyn3_loc3|$R $DL"
    "$t|unet3d_rep_cla_lv3_dyn3|$R $D"
    "$t|unet3d_rep_cla_lv3_loc3|$R $L"
  )
done

run_group 16_dynkernel_local "CLA: 3x3x3 dynamic kernel + local branch, and the kernel alone" "${CONFIGS[@]}"
