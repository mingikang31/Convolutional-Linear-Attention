#!/usr/bin/env bash
# 11 - MixFFN in the replace-mode attention stages (--attn-ffn mix), 3 seeds.
# The stages of 02 have a pointwise FFN, so the attention is their only spatial mixing. MixFFN (SegFormer's FFN:
# 1x1 -> 3x3 depthwise conv -> GELU -> 1x1) adds a 3x3 depthwise conv to every block. CLA does best in SegFormer,
# whose FFN has this conv: does the conv help CLA more than softmax / MHLA, i.e. does it supply the local detail
# linear attention lacks? "none" + MixFFN is the control: what the depthwise conv does on its own.
# U-Net with levels 1-2 and 1-3 replaced, PSPNet with its pyramid pooling replaced. +20 C parameters per block.
# Compare with the same names without _mixffn (02, and 13 for their seeds 1 and 2).
# Seed 0 has no suffix, like the other scripts.
# Run alone:  bash experiments/11_mixffn.sh    (settings: see common.sh; the same-init folders: see
#             test_scripts_sameinit/run_new_ablations.sh)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

R="--attn-mode replace --attn-ffn mix"
CONFIGS=()
for s in 0 1 2; do
  sfx=""; [ "$s" = 0 ] || sfx="_s$s"
  for a in none mha mhla cla; do
    CONFIGS+=(
      "unet_rep_${a}_lv2_mixffn$sfx|unet|$R --attn-levels 2 --attention $a --seed $s"
      "unet_rep_${a}_lv3_mixffn$sfx|unet|$R --attn-levels 3 --attention $a --seed $s"
      "pspnet_rep_${a}_mixffn$sfx|pspnet|$R --attention $a --seed $s"
    )
  done
done

run_group 11_mixffn "MixFFN in the replaced stages (U-Net levels 2 and 3, PSPNet), seeds 0-2" "${CONFIGS[@]}"
