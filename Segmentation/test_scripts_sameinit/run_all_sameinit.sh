#!/usr/bin/env bash
# The whole experiment suite (80 configurations x CUB, Pets, VOC) with the shared attention init
# (--attn-same-init, on by default) and SegFormer's LayerNorm after the mha K/V reduction. One run at a time, so
# ms/image, training time and memory stay comparable. About 126 h on an A100.
#
#   tmux new -s sameinit_all
#   bash ~/Convolutional-Linear-Attention/Segmentation/test_scripts_sameinit/run_all_sameinit.sh 2>&1 | tee ~/seg_sameinit_all.log
#
# Order: 1. SegFormer (the fixes matter most there)  2. everything else  3. one retry of failed runs.
# Finished runs are skipped, so rerunning this script resumes. Outputs: results_sameinit/, eval_sameinit/
# (summary.md, report/report.md, comparison.md = old vs. new). Checkpoints are kept in fp16 to fit the disk.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SEG=$(dirname "$HERE")
export RESULTS_ROOT=${RESULTS_ROOT:-$SEG/results_sameinit}
export EVAL_ROOT=${EVAL_ROOT:-$SEG/eval_sameinit}
export HALF_CKPT=${HALF_CKPT:-1}
PY=${PY:-/home/exouser/dit-venv/bin/python}
compare() { "$PY" "$HERE/compare.py" "$SEG/eval/experiments" "$EVAL_ROOT"; }

echo "######## Pass 1: SegFormer"
ONLY='^segformer' SCRIPTS="04_segformer 05_cla_ablations 06_resolution" bash "$SEG/experiments/run_all.sh"
compare
echo "######## Pass 2: everything else"
bash "$SEG/experiments/run_all.sh"
if [ -s "$EVAL_ROOT/failed.txt" ]; then
  echo "######## Pass 3: retrying failed runs"
  bash "$SEG/experiments/run_all.sh"
fi
compare
echo "######## Finished $(date): $(find "$EVAL_ROOT" -name metrics.json | wc -l) of 240 runs evaluated"
