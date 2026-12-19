#!/usr/bin/env bash
# 06 - Higher resolution: 512 px training crops, batch 8 (4x the positions of 256 px). Linear attention's cost
# grows linearly with the positions, softmax attention's quadratically: compare time, memory and accuracy
# with the 256 px runs of scripts 02 and 04.
# unet_rep_cla_lv5_512 (attention at every level, 512x512 at the top) needs more than 40 GB at batch 8, so it
# uses --grad-checkpoint: same batch and results, less memory, slower steps (its time is not comparable).
# Run alone:  bash experiments/06_resolution.sh    (settings: see common.sh)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

HI="--image-size 512 --batch-size 8"
CONFIGS=(
  "unet_512|unet|--attention none $HI"
  "unet_rep_mha_lv3_512|unet|--attn-mode replace --attn-levels 3 --attention mha $HI"
  "unet_rep_cla_lv3_512|unet|--attn-mode replace --attn-levels 3 --attention cla $HI"
  "unet_rep_cla_lv5_512|unet|--attn-mode replace --attn-levels 5 --attention cla $HI --grad-checkpoint"
  "segformer_b1_mha_512|segformer-b1|--attention mha $HI"
  "segformer_b1_mhla_512|segformer-b1|--attention mhla $HI"
  "segformer_b1_cla_512|segformer-b1|--attention cla $HI"
)

run_group 06_resolution "512 px training (batch 8)" "${CONFIGS[@]}"
