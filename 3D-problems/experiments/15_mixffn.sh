#!/usr/bin/env bash
# 15 - MixFFN (--attn-ffn mix): a 3x3x3 depthwise conv in the feed-forward of every transformer block
# (1x1x1 -> 3x3x3 depthwise -> GELU -> 1x1x1, SegFormer's FFN), for mha, mhla and cla. "none" + MixFFN is the control:
# what the depthwise conv does without any attention.
# Linear attention is global but blurry; on Moving MNIST the 3x3x3 local branch on V already took cla from 62 to 46
# (mha 50 -> 45). MixFFN puts the same kind of local step in the FFN instead, for every attention alike.
#   Moving MNIST 2x4x4 (1,280 positions)   none / mha / mhla / cla, seeds 0-2 (07 has seeds 1 and 2 of the baselines)
#   Moving MNIST 1x2x2 (10,240 positions)  mha / mhla / cla, seed 0 (4-7 h per run)
#   Hippocampus                            UNETR p8 and the 3D U-Net with levels 1-3 replaced, seed 0
#   Spleen                                 UNETR p8 seeds 0-2 (08 has the baselines' seeds); 3D U-Net replace, seed 0
# The fine runs come last, so the rest finishes first.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

M="--attn-ffn mix"
U="--model unetr --patch-size 8 $M"
R="--model unet3d --attn-mode replace --attn-levels 3 $M"
CONFIGS=()
for s in 0 1 2; do
  sfx=""; [ "$s" = 0 ] || sfx="_s$s"
  for a in none mha mhla cla; do CONFIGS+=("mmnist|${a}_mixffn$sfx|--attention $a $M --seed $s"); done
  for a in mha mhla cla; do CONFIGS+=("spleen|unetr_p8_${a}_mixffn$sfx|$U --attention $a --seed $s"); done
done
for a in mha mhla cla; do CONFIGS+=("hippocampus|unetr_p8_${a}_mixffn|$U --attention $a"); done
for t in hippocampus spleen; do
  for a in none mha mhla cla; do CONFIGS+=("$t|unet3d_rep_${a}_lv3_mixffn|$R --attention $a"); done
done
for a in mha mhla cla; do CONFIGS+=("mmnist_fine|fine_${a}_mixffn|--attention $a $M"); done

run_group 15_mixffn "MixFFN (3x3x3 depthwise conv in the FFN): Moving MNIST, Hippocampus, Spleen" "${CONFIGS[@]}"
