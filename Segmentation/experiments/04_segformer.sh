#!/usr/bin/env bash
# 04 - SegFormer B0 / B1 / B2 (from scratch), where the attention is the whole encoder. With cla the model is a
# fully convolutional transformer with no nn.Linear and no flattening.
#   mha = SegFormer's efficient attention (K/V reduced by the stage's sr ratio 8/4/2/1)
#   mhla / cla attend over every position with no reduction.
# The last two runs put kvt / convnn in every stage (4,096 positions in stage 1 at 256 px, full N x N scores):
# the heaviest runs in the suite, last so an out-of-memory failure costs nothing else.
# Run alone:  bash experiments/04_segformer.sh    (settings: see common.sh)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

CONFIGS=(
  "segformer_b0_mha|segformer-b0|--attention mha"
  "segformer_b0_mhla|segformer-b0|--attention mhla"
  "segformer_b0_cla|segformer-b0|--attention cla"
  "segformer_b1_mha|segformer-b1|--attention mha"
  "segformer_b1_mhla|segformer-b1|--attention mhla"
  "segformer_b1_cla|segformer-b1|--attention cla"
  "segformer_b2_mha|segformer-b2|--attention mha"
  "segformer_b2_mhla|segformer-b2|--attention mhla"
  "segformer_b2_cla|segformer-b2|--attention cla"
  "segformer_b0_kvt|segformer-b0|--attention kvt --attn-topk 64"
  "segformer_b0_convnn|segformer-b0|--attention convnn --attn-convnn-k 9"
)

run_group 04_segformer "SegFormer B0 / B1 / B2 with interchangeable attention" "${CONFIGS[@]}"
