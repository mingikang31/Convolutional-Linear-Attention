#!/usr/bin/env bash
# The 2026-12-31 ablations (experiments/11-13): MixFFN in the replaced stages, CLA with a 3x3 dynamic kernel and a
# 3x3 local branch, and seeds 1-2 of their baselines. One run at a time; same settings and output folders as the
# sameinit suite (results_sameinit/, eval_sameinit/), so the reports put them next to the finished runs.
#
#   tmux new -s seg_new
#   bash ~/Convolutional-Linear-Attention/Segmentation/test_scripts_sameinit/run_new_ablations.sh 2>&1 | tee -a ~/seg_new.log
#
# All three scripts on one A100: roughly 110 h (11: ~40 h, 12: ~45 h, 13: ~25 h; estimated from the training times
# of the same models in eval_sameinit/summary.csv, not measured). To split them over nodes, pick scripts:
#   SCRIPTS=11_mixffn bash .../run_new_ablations.sh                 # node A
#   SCRIPTS="12_dynkernel_local 13_replace_seeds" bash ...          # node B
# Results are keyed by configuration name, so copy the folders of each node into results_sameinit/ and
# eval_sameinit/ afterwards (no name appears on two nodes). Finished runs are skipped: rerunning resumes.
# Failed runs get one retry. Do not pull Segmentation/ or Module/ on a node while this runs.
# Disk: about 280 runs x 40-65 MB fp16 checkpoints = ~15 GB; free space first if needed (see SAMEINIT_NOTES.md).
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SEG=$(dirname "$HERE")
export RESULTS_ROOT=${RESULTS_ROOT:-$SEG/results_sameinit}
export EVAL_ROOT=${EVAL_ROOT:-$SEG/eval_sameinit}
export HALF_CKPT=${HALF_CKPT:-1}
export SCRIPTS=${SCRIPTS:-"11_mixffn 12_dynkernel_local 13_replace_seeds"}

echo "######## Started $(date): $SCRIPTS"
bash "$SEG/experiments/run_all.sh"
if [ -s "$EVAL_ROOT/failed.txt" ]; then
  echo "######## Retrying failed runs"
  bash "$SEG/experiments/run_all.sh"
fi
echo "######## Finished $(date)"
