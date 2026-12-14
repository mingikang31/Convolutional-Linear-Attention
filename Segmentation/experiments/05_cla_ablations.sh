#!/usr/bin/env bash
# 05 - CLA design choices, in two models where CLA does all the spatial mixing it gets:
#   SegFormer-B1 with CLA (the whole encoder), and U-Net with levels 1-2 replaced by CLA stages.
# Feature map (elu / relu / softmax / focused), block-mixed context (--attn-num-blocks), depthwise local branch
# (--attn-local-kernel), strided K/V (--attn-kv-stride), heads (--attn-head-dim), stage depth, and the
# grouped-1x1-conv backend (same math as the default batched matmul: a speed check, accuracy should match).
# Run alone:  bash experiments/05_cla_ablations.sh    (settings: see common.sh)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

S="segformer-b1|--attention cla"
U="unet|--attn-mode replace --attn-levels 2 --attention cla"
CONFIGS=(
  "segformer_b1_cla|$S"
  "segformer_b1_cla_relu|$S --attn-feature-map relu"
  "segformer_b1_cla_softmax|$S --attn-feature-map softmax"
  "segformer_b1_cla_focused|$S --attn-feature-map focused"
  "segformer_b1_cla_blk2|$S --attn-num-blocks 2"
  "segformer_b1_cla_blk4|$S --attn-num-blocks 4"
  "segformer_b1_cla_loc3|$S --attn-local-kernel 3"
  "segformer_b1_cla_blk2_loc3|$S --attn-num-blocks 2 --attn-local-kernel 3"
  "segformer_b1_cla_kv2|$S --attn-kv-stride 2"
  "segformer_b1_cla_convbackend|$S --attn-backend conv"
  "unet_rep_cla_lv2|$U"
  "unet_rep_cla_lv2_relu|$U --attn-feature-map relu"
  "unet_rep_cla_lv2_softmax|$U --attn-feature-map softmax"
  "unet_rep_cla_lv2_blk2|$U --attn-num-blocks 2"
  "unet_rep_cla_lv2_loc3|$U --attn-local-kernel 3"
  "unet_rep_cla_lv2_blk2_loc3|$U --attn-num-blocks 2 --attn-local-kernel 3"
  "unet_rep_cla_lv2_hd32|$U --attn-head-dim 32"
  "unet_rep_cla_lv2_d1|$U --attn-depth 1"
)

run_group 05_cla_ablations "CLA ablations (SegFormer-B1 and U-Net with CLA stages)" "${CONFIGS[@]}"
