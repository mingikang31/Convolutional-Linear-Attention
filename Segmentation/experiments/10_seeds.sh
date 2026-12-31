#!/usr/bin/env bash
# 10 - Seeds 1 and 2 of SegFormer-B2 with softmax and CLA, PSPNet with softmax and CLA in place of the pyramid pooling,
# and the original PSPNet. Seed 0 comes from scripts 01, 02 and 04; means and standard deviations are in the report.
# Run alone:  bash experiments/10_seeds.sh    (settings: see common.sh)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

CONFIGS=()
for s in 1 2; do
  CONFIGS+=(
    "segformer_b2_mha_s$s|segformer-b2|--attention mha --seed $s"
    "segformer_b2_cla_s$s|segformer-b2|--attention cla --seed $s"
    "pspnet_s$s|pspnet|--attention none --seed $s"
    "pspnet_rep_mha_s$s|pspnet|--attn-mode replace --attention mha --seed $s"
    "pspnet_rep_cla_s$s|pspnet|--attn-mode replace --attention cla --seed $s"
  )
done

run_group 10_seeds "Seeds 1 and 2: SegFormer-B2 and PSPNet" "${CONFIGS[@]}"
