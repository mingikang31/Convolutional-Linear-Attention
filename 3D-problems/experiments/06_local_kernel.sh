#!/usr/bin/env bash
# 06 - Does the gain of cla_loc3 come from CLA or from the convolution? MHA and MHLA with the same 3x3x3 depthwise
# local branch on V, Moving MNIST (tubelet 2x4x4). Reference rows (01, 05) are skipped if already done.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

V=mmnist
CONFIGS=(
  "$V|mha|--attention mha"
  "$V|mhla|--attention mhla"
  "$V|cla|--attention cla"
  "$V|cla_loc3|--attention cla --attn-local-kernel 3"
  "$V|mha_loc3|--attention mha --attn-local-kernel 3"
  "$V|mhla_loc3|--attention mhla --attn-local-kernel 3"
)

run_group 06_local_kernel "Local 3x3x3 branch for every attention (Moving MNIST 2x4x4)" "${CONFIGS[@]}"
