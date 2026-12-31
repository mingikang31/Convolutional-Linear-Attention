#!/usr/bin/env bash
# 13 - FLICK on 10,240 tokens (Moving MNIST, tubelet 1x2x2), next to 02's MHA / MHLA / CLA (already done, skipped).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
source "$HERE3D/experiments/flick_configs.sh"

CONFIGS=()
for a in mha mhla cla; do CONFIGS+=("mmnist_fine|fine_$a|--attention $a"); done
for n in "${FLICK_NAMES[@]}"; do CONFIGS+=("mmnist_fine|fine_$n|${FLICK_FLAGS[$n]}"); done

run_group 13_flick_fine "FLICK on 10,240 tokens (Moving MNIST 1x2x2)" "${CONFIGS[@]}"
