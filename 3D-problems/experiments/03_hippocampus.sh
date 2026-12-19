#!/usr/bin/env bash
# 03 - Hippocampus MRI segmentation (MSD Task04; anterior / posterior hippocampus), whole 48x64x48 volumes.
# 3D U-Net (nnU-Net-style; levels 48x64x48 -> 24x32x24 -> 12x16x12 -> 6x8x6 -> 3x4x3):
#   unet3d                      no attention (reference)
#   unet3d_<attn>_lv3           attention blocks inserted after the convs at the three lowest levels
#                               (up to 12x16x12 = 2,304 positions)
#   unet3d_rep_<attn>_lv3       the convs of those levels replaced by attention (none = no spatial mixing)
# UNETR (ViT encoder on 3D patches, conv decoder; the original flattens for softmax attention):
#   unetr_p16 / p8 / p4         patch 16 / 8 / 4: 3x4x3 = 36 / 6x8x6 = 288 / 12x16x12 = 2,304 positions
# Run alone:  bash experiments/03_hippocampus.sh    (settings: see common.sh)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

T=hippocampus
R="--model unet3d --attn-mode replace --attn-levels 3"
U="--model unetr"
CONFIGS=(
  "$T|unet3d|--model unet3d --attention none"
  "$T|unet3d_mha_lv3|--model unet3d --attention mha --attn-levels 3"
  "$T|unet3d_mhla_lv3|--model unet3d --attention mhla --attn-levels 3"
  "$T|unet3d_cla_lv3|--model unet3d --attention cla --attn-levels 3"
  "$T|unet3d_rep_none_lv3|$R --attention none"
  "$T|unet3d_rep_mha_lv3|$R --attention mha"
  "$T|unet3d_rep_mhla_lv3|$R --attention mhla"
  "$T|unet3d_rep_cla_lv3|$R --attention cla"
  "$T|unetr_p16_mha|$U --patch-size 16 --attention mha"
  "$T|unetr_p16_cla|$U --patch-size 16 --attention cla"
  "$T|unetr_p8_mha|$U --patch-size 8 --attention mha"
  "$T|unetr_p8_mhla|$U --patch-size 8 --attention mhla"
  "$T|unetr_p8_cla|$U --patch-size 8 --attention cla"
  "$T|unetr_p8_kvt|$U --patch-size 8 --attention kvt --attn-topk 64"
  "$T|unetr_p8_convnn|$U --patch-size 8 --attention convnn --attn-convnn-k 9"
  "$T|unetr_p4_mha|$U --patch-size 4 --attention mha"
  "$T|unetr_p4_mhla|$U --patch-size 4 --attention mhla"
  "$T|unetr_p4_cla|$U --patch-size 4 --attention cla"
)

run_group 03_hippocampus "Hippocampus (MSD Task04): 3D U-Net and UNETR with attention swapped" "${CONFIGS[@]}"
