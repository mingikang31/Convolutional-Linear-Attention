#!/usr/bin/env bash
# 03 - Attention added after the convolutions (--attn-mode insert, the default): every convolution stays and
# transformer blocks are inserted at the lowest-resolution features.
# U-Net level 1 = after the bottleneck (16x16 at 256 px), level 3 = also after the 1/8 and 1/4 decoder stages
# (4,096 positions). kvt and convnn build N x N scores, so they run at level 1 only.
# convnn-fast (Triton kernels) is added when triton is installed.
# Run alone:  bash experiments/03_attention_insert.sh    (settings: see common.sh)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

CONFIGS=(
  "unet|unet|--attention none"
  "unet_mha|unet|--attention mha"
  "unet_mhla|unet|--attention mhla"
  "unet_cla|unet|--attention cla"
  "unet_kvt|unet|--attention kvt --attn-topk 64"
  "unet_convnn|unet|--attention convnn --attn-convnn-k 9"
  "unet_convnn_sampled|unet|--attention convnn-sampled --attn-convnn-k 9 --attn-num-samples 64"
  "unet_mha_lv3|unet|--attention mha --attn-levels 3"
  "unet_mhla_lv3|unet|--attention mhla --attn-levels 3"
  "unet_cla_lv3|unet|--attention cla --attn-levels 3"
  "deeplabv3plus|deeplabv3plus|--attention none"
  "deeplabv3plus_mha|deeplabv3plus|--attention mha"
  "deeplabv3plus_cla|deeplabv3plus|--attention cla"
  "pspnet|pspnet|--attention none"
  "pspnet_mha|pspnet|--attention mha"
  "pspnet_cla|pspnet|--attention cla"
)
if have_triton; then
  CONFIGS+=("unet_convnn_fast|unet|--attention convnn-fast --attn-convnn-k 9")
fi

run_group 03_attention_insert "Attention added after the convolutions (--attn-mode insert)" "${CONFIGS[@]}"
