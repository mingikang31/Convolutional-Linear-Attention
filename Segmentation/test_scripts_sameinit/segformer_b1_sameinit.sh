#!/usr/bin/env bash
# SegFormer-B1 with mha / mhla / cla on CUB, Pets and VOC (9 runs), retrained after two fixes in
# models/segformer.py (--segformer-same-init, on by default):
#   1. every attention type starts from the same projection init (before: conv and nn.Linear layers differed)
#   2. mha has SegFormer's LayerNorm after its K/V reduction (before: missing)
# Everything else (epochs, batch, lr, seed, image size) is as in experiments/04_segformer.sh, and the
# configuration names are the same, so the results compare directly with eval/experiments.
#
#   tmux new -s sameinit
#   bash ~/Convolutional-Linear-Attention/Segmentation/test_scripts_sameinit/segformer_b1_sameinit.sh 2>&1 | tee ~/seg_sameinit.log
#
# Outputs: Segmentation/results_sameinit/<dataset>/<name>/, Segmentation/eval_sameinit/<dataset>/<name>/,
# eval_sameinit/summary.md and eval_sameinit/comparison.md (old vs. new). Rerunning skips finished runs.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SEG=$(dirname "$HERE")
export RESULTS_ROOT=${RESULTS_ROOT:-$SEG/results_sameinit}
export EVAL_ROOT=${EVAL_ROOT:-$SEG/eval_sameinit}
source "$SEG/experiments/common.sh"
check_env

CONFIGS=(
  "segformer_b1_mha|segformer-b1|--attention mha --segformer-same-init"
  "segformer_b1_mhla|segformer-b1|--attention mhla --segformer-same-init"
  "segformer_b1_cla|segformer-b1|--attention cla --segformer-same-init"
)
status=0
run_group segformer_b1_sameinit "SegFormer-B1, same attention init and LayerNorm after the mha K/V reduction" "${CONFIGS[@]}" || status=1
"$PY" "$HERE/compare.py" "$SEG/eval/experiments" "$EVAL_ROOT"
exit $status
