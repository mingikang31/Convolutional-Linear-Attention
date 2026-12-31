#!/usr/bin/env bash
# 12 - CLA with a 3x3 dynamic kernel and a 3x3 local branch (--attn-dynamic-kernel 3 --attn-local-kernel 3),
# and each change alone, 3 seeds.
# In DiT the 3x3 dynamic kernel was the best CLA change (FID 92.8 -> 44.4) and blocks + local branch the second
# (97.2 -> 44.9). The dynamic kernel compares positions by their 3x3 neighborhoods inside the attention (no new
# parameters); the local branch adds a 3x3 depthwise conv of V to the output. Here: does that carry over to
# segmentation, and do the two add up?
# U-Net with levels 1-2 and 1-3 replaced, PSPNet with its pyramid pooling replaced, SegFormer-B2.
# unet_rep_cla_lv2_loc3 (seed 0) is already done by 05 and is skipped. The plain CLA runs to compare with:
# 02 / 04 (seed 0), 10 and 13 (seeds 1 and 2).
# Run alone:  bash experiments/12_dynkernel_local.sh    (settings: see common.sh; the same-init folders: see
#             test_scripts_sameinit/run_new_ablations.sh)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

R="--attn-mode replace --attention cla"
variant() {
  case $1 in
    dyn3_loc3) echo "--attn-dynamic-kernel 3 --attn-local-kernel 3" ;;
    dyn3) echo "--attn-dynamic-kernel 3" ;;
    loc3) echo "--attn-local-kernel 3" ;;
  esac
}
CONFIGS=()
for s in 0 1 2; do
  sfx=""; [ "$s" = 0 ] || sfx="_s$s"
  for v in dyn3_loc3 dyn3 loc3; do
    V=$(variant "$v")
    CONFIGS+=(
      "unet_rep_cla_lv2_$v$sfx|unet|$R --attn-levels 2 $V --seed $s"
      "unet_rep_cla_lv3_$v$sfx|unet|$R --attn-levels 3 $V --seed $s"
      "pspnet_rep_cla_$v$sfx|pspnet|$R $V --seed $s"
      "segformer_b2_cla_$v$sfx|segformer-b2|--attention cla $V --seed $s"
    )
  done
done

run_group 12_dynkernel_local "CLA: 3x3 dynamic kernel + 3x3 local branch, and each alone; seeds 0-2" "${CONFIGS[@]}"
