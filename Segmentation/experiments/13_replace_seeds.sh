#!/usr/bin/env bash
# 13 - Seeds for the baselines of 11 and 12 that only have seed 0: U-Net with levels 1-2 and 1-3 replaced by none /
# mha / mhla / cla stages (pointwise FFN), seeds 1 and 2; PSPNet with an MHLA stage (new, seeds 0-2) and with a
# stage without attention (seeds 1 and 2). PSPNet with mha / cla stages already has seeds 1 and 2 (10).
# Run alone:  bash experiments/13_replace_seeds.sh    (settings: see common.sh; the same-init folders: see
#             test_scripts_sameinit/run_new_ablations.sh)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

R="--attn-mode replace"
CONFIGS=("pspnet_rep_mhla|pspnet|$R --attention mhla")
for s in 1 2; do
  for a in none mha mhla cla; do
    CONFIGS+=(
      "unet_rep_${a}_lv2_s$s|unet|$R --attn-levels 2 --attention $a --seed $s"
      "unet_rep_${a}_lv3_s$s|unet|$R --attn-levels 3 --attention $a --seed $s"
    )
  done
  CONFIGS+=(
    "pspnet_rep_mhla_s$s|pspnet|$R --attention mhla --seed $s"
    "pspnet_rep_none_s$s|pspnet|$R --attention none --seed $s"
  )
done

run_group 13_replace_seeds "Seeds of the replace-mode baselines (U-Net levels 2 and 3, PSPNet)" "${CONFIGS[@]}"
