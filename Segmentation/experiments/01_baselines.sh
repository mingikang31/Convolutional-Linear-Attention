#!/usr/bin/env bash
# 01 - Classic segmentation models without attention, plus SegFormer-B1 with its own (softmax) attention and
# with CLA. The reference numbers for every later script.
#   fcn8s / segnet / pspnet / deeplabv3plus: ImageNet-pretrained backbones; unet / segformer: from scratch.
# Run alone:  bash experiments/01_baselines.sh    (settings: see common.sh)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

CONFIGS=(
  "unet|unet|--attention none"
  "fcn8s|fcn8s|--attention none"
  "segnet|segnet|--attention none"
  "pspnet|pspnet|--attention none"
  "deeplabv3plus|deeplabv3plus|--attention none"
  "segformer_b1_mha|segformer-b1|--attention mha"
  "segformer_b1_cla|segformer-b1|--attention cla"
)

run_group 01_baselines "Classic models without attention, and SegFormer-B1" "${CONFIGS[@]}"
