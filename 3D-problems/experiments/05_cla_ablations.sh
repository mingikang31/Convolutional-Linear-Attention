#!/usr/bin/env bash
# 05 - CLA3d ablations on Moving MNIST (tubelet 2x4x4, 5 x 16 x 16 grid) and Hippocampus (UNETR p8, 6 x 8 x 6).
# Reference rows: cla (01) and unetr_p8_cla (03) are the same runs (skipped if already done).
#   feature map        elu (default) / relu / softmax / focused
#   context            block-mixed context grid (--attn-num-blocks), depthwise local branch (--attn-local-kernel)
#   projections        3x3x3 Q/K/V convs (--attn-qkv-kernel 3), K/V on a 2x coarser grid (--attn-kv-stride 2)
#   heads              head dim 32 (twice the heads)
#   factorization      divided: CLA1d over time then CLA2d over space (video only)
#   backend            per-sample 1x1x1 grouped conv instead of einsum (same math; speed only)
# Run alone:  bash experiments/05_cla_ablations.sh    (settings: see common.sh)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

V=mmnist
H=hippocampus
P="--model unetr --patch-size 8 --attention cla"
CONFIGS=(
  "$V|cla|--attention cla"
  "$V|cla_relu|--attention cla --attn-feature-map relu"
  "$V|cla_softmax|--attention cla --attn-feature-map softmax"
  "$V|cla_focused|--attention cla --attn-feature-map focused"
  "$V|cla_blk1x2x2|--attention cla --attn-num-blocks 1 2 2"
  "$V|cla_loc3|--attention cla --attn-local-kernel 3"
  "$V|cla_blk1x2x2_loc3|--attention cla --attn-num-blocks 1 2 2 --attn-local-kernel 3"
  "$V|cla_qkv3|--attention cla --attn-qkv-kernel 3"
  "$V|cla_kv2|--attention cla --attn-kv-stride 2"
  "$V|cla_hd32|--attention cla --attn-head-dim 32"
  "$V|cla_divided|--attention cla --attn-pattern divided"
  "$V|cla_convbk|--attention cla --attn-backend conv"
  "$H|unetr_p8_cla|$P"
  "$H|unetr_p8_cla_relu|$P --attn-feature-map relu"
  "$H|unetr_p8_cla_focused|$P --attn-feature-map focused"
  "$H|unetr_p8_cla_blk2|$P --attn-num-blocks 2"
  "$H|unetr_p8_cla_loc3|$P --attn-local-kernel 3"
  "$H|unetr_p8_cla_blk2_loc3|$P --attn-num-blocks 2 --attn-local-kernel 3"
  "$H|unetr_p8_cla_qkv3|$P --attn-qkv-kernel 3"
  "$H|unetr_p8_cla_kv2|$P --attn-kv-stride 2"
)

run_group 05_cla_ablations "CLA3d ablations (Moving MNIST 2x4x4, Hippocampus UNETR p8)" "${CONFIGS[@]}"
