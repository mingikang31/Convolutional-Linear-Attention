#!/usr/bin/env bash
# 02 - Swap convolutions for attention (--attn-mode replace).
# U-Net: the DoubleConvs (two 3x3 convs) at the lowest --attn-levels resolutions, in the encoder, bottleneck and
# decoder, become attention stages (1x1 projection + 2 transformer blocks with a pointwise FFN), so those
# levels mix space only through the attention. Same slot, different attention:
#   none = the stage without any spatial mixing (control), mha = softmax, mhla = linear, cla = convolutional
#   linear, kvt = top-k softmax, convnn / convnn-sampled = ConvNN.
# Levels at 256 px: 1 = bottleneck 16x16, 2 = also 32x32, 3 = also 64x64 (4,096 positions),
#   5 = every level down to 256x256 (65,536 positions): a U-Net with no 3x3 convolution at all.
# kvt and convnn build N x N scores, so they stop at level 2; softmax (fused SDPA) goes to level 3; level 5 is
# linear attention only.
# DeepLabV3+ / PSPNet: an attention stage takes the place of ASPP / the pyramid pooling module.
# Run alone:  bash experiments/02_conv_replace.sh    (settings: see common.sh)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

R="--attn-mode replace"
CONFIGS=(
  "unet|unet|--attention none"
  # bottleneck only (1/16)
  "unet_rep_none_lv1|unet|$R --attn-levels 1 --attention none"
  "unet_rep_mha_lv1|unet|$R --attn-levels 1 --attention mha"
  "unet_rep_mhla_lv1|unet|$R --attn-levels 1 --attention mhla"
  "unet_rep_cla_lv1|unet|$R --attn-levels 1 --attention cla"
  "unet_rep_kvt_lv1|unet|$R --attn-levels 1 --attention kvt --attn-topk 64"
  "unet_rep_convnn_lv1|unet|$R --attn-levels 1 --attention convnn --attn-convnn-k 9"
  "unet_rep_convnn_sampled_lv1|unet|$R --attn-levels 1 --attention convnn-sampled --attn-convnn-k 9 --attn-num-samples 64"
  # 1/16 and 1/8
  "unet_rep_none_lv2|unet|$R --attn-levels 2 --attention none"
  "unet_rep_mha_lv2|unet|$R --attn-levels 2 --attention mha"
  "unet_rep_mhla_lv2|unet|$R --attn-levels 2 --attention mhla"
  "unet_rep_cla_lv2|unet|$R --attn-levels 2 --attention cla"
  "unet_rep_kvt_lv2|unet|$R --attn-levels 2 --attention kvt --attn-topk 64"
  "unet_rep_convnn_lv2|unet|$R --attn-levels 2 --attention convnn --attn-convnn-k 9"
  # 1/16 to 1/4
  "unet_rep_none_lv3|unet|$R --attn-levels 3 --attention none"
  "unet_rep_mha_lv3|unet|$R --attn-levels 3 --attention mha"
  "unet_rep_mhla_lv3|unet|$R --attn-levels 3 --attention mhla"
  "unet_rep_cla_lv3|unet|$R --attn-levels 3 --attention cla"
  # every level: no 3x3 convolutions left
  "unet_rep_none_lv5|unet|$R --attn-levels 5 --attention none"
  "unet_rep_mhla_lv5|unet|$R --attn-levels 5 --attention mhla"
  "unet_rep_cla_lv5|unet|$R --attn-levels 5 --attention cla"
  # context module of the pretrained-backbone models
  "deeplabv3plus|deeplabv3plus|--attention none"
  "deeplabv3plus_rep_none|deeplabv3plus|$R --attention none"
  "deeplabv3plus_rep_mha|deeplabv3plus|$R --attention mha"
  "deeplabv3plus_rep_cla|deeplabv3plus|$R --attention cla"
  "deeplabv3plus_rep_convnn|deeplabv3plus|$R --attention convnn --attn-convnn-k 9"
  "pspnet|pspnet|--attention none"
  "pspnet_rep_none|pspnet|$R --attention none"
  "pspnet_rep_mha|pspnet|$R --attention mha"
  "pspnet_rep_cla|pspnet|$R --attention cla"
)

run_group 02_conv_replace "Convolutions replaced by attention (--attn-mode replace)" "${CONFIGS[@]}"
