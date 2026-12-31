#!/usr/bin/env bash
# 10 - Seeds 1 and 2 of mha_loc3 and mhla_loc3 (06), so they compare with the three seeds of cla_loc3 (05, 07).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

V=mmnist
CONFIGS=()
for s in 1 2; do
  for a in mha mhla; do CONFIGS+=("$V|${a}_loc3_s$s|--attention $a --attn-local-kernel 3 --seed $s"); done
done

run_group 10_seeds_local "Seeds 1 and 2 with the local branch (Moving MNIST 2x4x4)" "${CONFIGS[@]}"
