#!/usr/bin/env bash
# 04 - Spleen CT segmentation (MSD Task09), 96^3 crops, sliding-window inference over whole scans.
# This is the UNETR paper's setting (ViT-B on 16^3 patches, softmax attention over 6^3 = 216 tokens).
# Smaller patches give 12^3 = 1,728 (p8) and 24^3 = 13,824 (p4) positions: the token count where flattening to
# a sequence gets expensive and CLA3d keeps the grid.
# 3D U-Net levels: 96^3 -> 48^3 -> 24^3 -> 12^3 -> 6^3. Insert: attention at the two lowest levels (1,728
# positions); replace: the three lowest levels (13,824 positions) become attention stages.
# Run alone:  bash experiments/04_spleen.sh    (settings: see common.sh)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

T=spleen
R="--model unet3d --attn-mode replace --attn-levels 3"
U="--model unetr"
CONFIGS=(
  "$T|unet3d|--model unet3d --attention none"
  "$T|unet3d_mha_lv2|--model unet3d --attention mha --attn-levels 2"
  "$T|unet3d_cla_lv2|--model unet3d --attention cla --attn-levels 2"
  "$T|unet3d_rep_none_lv3|$R --attention none"
  "$T|unet3d_rep_mha_lv3|$R --attention mha"
  "$T|unet3d_rep_mhla_lv3|$R --attention mhla"
  "$T|unet3d_rep_cla_lv3|$R --attention cla"
  "$T|unetr_p16_mha|$U --patch-size 16 --attention mha"
  "$T|unetr_p16_cla|$U --patch-size 16 --attention cla"
  "$T|unetr_p8_mha|$U --patch-size 8 --attention mha"
  "$T|unetr_p8_mhla|$U --patch-size 8 --attention mhla"
  "$T|unetr_p8_cla|$U --patch-size 8 --attention cla"
  "$T|unetr_p4_mha|$U --patch-size 4 --attention mha"
  "$T|unetr_p4_mhla|$U --patch-size 4 --attention mhla"
  "$T|unetr_p4_cla|$U --patch-size 4 --attention cla"
)

run_group 04_spleen "Spleen (MSD Task09): 3D U-Net and UNETR with attention swapped" "${CONFIGS[@]}"
