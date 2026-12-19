#!/usr/bin/env bash
# 02 - Moving MNIST with fine tubelets 1x2x2: a 10 x 32 x 32 grid, 10,240 positions per clip (8x 01's).
# Where flattening hurts: softmax attention over 10,240 tokens costs 64x the score FLOPs of 01, while linear
# attention (mhla) and CLA3d grow linearly. kvt / convnn build the full N x N scores (16 x 10,240^2 x heads
# floats per layer) and do not fit, so they are left out. VIDEO_EPOCHS_FINE epochs (default 100).
# Run alone:  bash experiments/02_video_fine_tokens.sh    (settings: see common.sh)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

T=mmnist_fine
CONFIGS=(
  "$T|fine_mha|--attention mha"
  "$T|fine_mha_divided|--attention mha --attn-pattern divided"
  "$T|fine_mhla|--attention mhla"
  "$T|fine_cla|--attention cla"
  "$T|fine_cla_divided|--attention cla --attn-pattern divided"
  "$T|fine_cla_blk2_loc3|--attention cla --attn-num-blocks 2 --attn-local-kernel 3"
)

run_group 02_video_fine_tokens "Moving MNIST, tubelet 1x2x2 (10,240 positions): attention at fine resolution" "${CONFIGS[@]}"
