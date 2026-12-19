#!/usr/bin/env bash
# 01 - Moving MNIST video prediction (10 -> 10 frames, 64x64) with a space-time transformer, the attention swapped.
# Tubelets of 2x4x4 make a 5 x 16 x 16 grid: 1,280 positions per clip. This is the ViViT / TimeSformer setting:
#   mha            joint space-time softmax attention over the flattened 1,280 tokens (ViViT model 1)
#   mha_divided    TimeSformer: attention over time (5) at each place, then over space (16x16) in each frame
#   mhla           linear attention on the flattened tokens
#   cla            CLA3d on the (T, H, W) grid, no flattening; cla_divided: CLA1d over time then CLA2d over space
#   cla_blk..loc3  CLA3d with block-mixed context (1x2x2 blocks: T=5 is odd) and a 3x3x3 local branch
#   kvt / convnn / convnn_sampled   top-k softmax / ConvNN on the flattened tokens
#   none           no attention at all (pointwise MLP blocks only): the control, no mixing between positions
# Run alone:  bash experiments/01_video_attention.sh    (settings: see common.sh)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

T=mmnist
CONFIGS=(
  "$T|none|--attention none"
  "$T|mha|--attention mha"
  "$T|mha_divided|--attention mha --attn-pattern divided"
  "$T|mhla|--attention mhla"
  "$T|cla|--attention cla"
  "$T|cla_divided|--attention cla --attn-pattern divided"
  "$T|cla_blk1x2x2_loc3|--attention cla --attn-num-blocks 1 2 2 --attn-local-kernel 3"
  "$T|kvt|--attention kvt --attn-topk 64"
  "$T|convnn|--attention convnn --attn-convnn-k 9"
  "$T|convnn_sampled|--attention convnn-sampled --attn-convnn-k 9 --attn-num-samples 64"
)
have_triton && CONFIGS+=("$T|convnn_fast|--attention convnn-fast --attn-convnn-k 9")

run_group 01_video_attention "Moving MNIST, tubelet 2x4x4 (1,280 positions): attention compared" "${CONFIGS[@]}"
