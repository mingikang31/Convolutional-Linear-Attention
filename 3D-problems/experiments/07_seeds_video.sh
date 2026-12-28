#!/usr/bin/env bash
# 07 - Seeds 1 and 2 of the main Moving MNIST runs (seed 0 is in 01 / 05). The validation and test sets are fixed:
# the seed changes the initial weights and the generated training sequences. Mean and std: experiments/seeds.py
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

V=mmnist
CONFIGS=()
for s in 1 2; do
  CONFIGS+=(
    "$V|mha_s$s|--attention mha --seed $s"
    "$V|mhla_s$s|--attention mhla --seed $s"
    "$V|cla_s$s|--attention cla --seed $s"
    "$V|cla_loc3_s$s|--attention cla --attn-local-kernel 3 --seed $s"
    "$V|mha_divided_s$s|--attention mha --attn-pattern divided --seed $s"
  )
done

run_group 07_seeds_video "Seeds 1 and 2 (Moving MNIST 2x4x4)" "${CONFIGS[@]}"
