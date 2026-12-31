#!/usr/bin/env bash
# FLICK in segmentation (experiments/07-09), then extra seeds of the main baselines (10). One run at a time.
#
#   tmux new -s flick_seg
#   bash ~/Convolutional-Linear-Attention/Segmentation/test_scripts_flick/run_flick_and_seeds.sh 2>&1 | tee -a ~/seg_flick.log
#
# Same settings and output folders as the sameinit suite (results_sameinit/, eval_sameinit/), so the reports put FLICK
# next to the finished mha / mhla / cla runs. Finished runs are skipped: rerunning resumes. Failed runs get one retry.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SEG=$(dirname "$HERE")
export RESULTS_ROOT=${RESULTS_ROOT:-$SEG/results_sameinit}
export EVAL_ROOT=${EVAL_ROOT:-$SEG/eval_sameinit}
export HALF_CKPT=${HALF_CKPT:-1}
export SCRIPTS=${SCRIPTS:-"07_flick 09_flick_512 08_flick_seeds 10_seeds"}

echo "######## Started $(date): $SCRIPTS"
bash "$SEG/experiments/run_all.sh"
if [ -s "$EVAL_ROOT/failed.txt" ]; then
  echo "######## Retrying failed runs"
  bash "$SEG/experiments/run_all.sh"
fi
echo "######## Finished $(date)"
