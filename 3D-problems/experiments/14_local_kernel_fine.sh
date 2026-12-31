#!/usr/bin/env bash
# 14 - The local 3x3x3 branch alone on 10,240 tokens (Moving MNIST, tubelet 1x2x2): does MHA + local kernel still win at
# longer sequences, and how much of 02's fine_cla_blk2_loc3 comes from the kernel? 02's runs are done and skipped.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

T=mmnist_fine
CONFIGS=()
for a in mha mhla cla; do CONFIGS+=("$T|fine_$a|--attention $a"); done
CONFIGS+=("$T|fine_cla_blk2_loc3|--attention cla --attn-num-blocks 2 --attn-local-kernel 3")
for a in mha mhla cla; do CONFIGS+=("$T|fine_${a}_loc3|--attention $a --attn-local-kernel 3"); done

run_group 14_local_kernel_fine "Local 3x3x3 branch on 10,240 tokens (Moving MNIST 1x2x2)" "${CONFIGS[@]}"
