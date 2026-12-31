#!/usr/bin/env bash
# Runs every 3D experiment script in order, then writes the tables (summarize.py -> $RESULTS_ROOT/summary.md,
# all_results.csv). One command, then wait:
#
#   tmux new -s 3d
#   bash ~/Convolutional-Linear-Attention/3D-problems/experiments/run_all.sh 2>&1 | tee ~/3d_experiments.log
#   (detach with Ctrl+b d; reattach with tmux attach -t 3d)
#
# Scripts (each also runs on its own, e.g. bash experiments/03_hippocampus.sh):
#   01_video_attention    Moving MNIST, 1,280 positions: none / mha / mha divided / mhla / cla / kvt
#   02_video_fine_tokens  Moving MNIST, 10,240 positions: mha / mhla / cla (joint and divided)
#   03_hippocampus        MSD Task04: 3D U-Net (insert / replace) and UNETR p16 / p8 / p4
#   04_spleen             MSD Task09: 3D U-Net and UNETR p16 / p8 / p4 (the UNETR paper's setting at p16)
#   05_cla_ablations      CLA3d options on Moving MNIST and Hippocampus
# Second round (not in the default list; run with experiments/run_round2.sh):
#   06_local_kernel       MHA / MHLA with CLA's 3x3x3 local branch
#   07_seeds_video        seeds 1 and 2 of the main Moving MNIST runs
#   08_seeds_spleen       seeds 1 and 2 of Spleen UNETR p8
#   09_feature_maps       elu / relu / softmax / focused / performer for CLA and MHLA
#   10_seeds_local        seeds 1 and 2 of MHA / MHLA with the local branch
# Third round (run with experiments/run_round3.sh): FLICK in the four configurations of the diffusion runs
#   11_flick              Moving MNIST 1,280 positions, Spleen and Hippocampus UNETR p8
#   12_flick_seeds        seeds 1 and 2 on Moving MNIST and Spleen
#   13_flick_fine         Moving MNIST, 10,240 positions
# Fourth round (run with experiments/run_round4.sh):
#   14_local_kernel_fine  MHA / MHLA / CLA with the local branch, Moving MNIST, 10,240 positions
# Fifth round (run with experiments/run_round5.sh):
#   15_mixffn             MixFFN (3x3x3 depthwise conv in the FFN) for none / mha / mhla / cla, every task
#   16_dynkernel_local    CLA with a 3x3x3 dynamic kernel + local branch, and the kernel alone, every task
#
# Safe to stop and restart: finished runs (metrics.json present) are skipped, a run with last.pt but no
# metrics.json is only evaluated, so a restart resumes with the first unfinished run (an interrupted training
# starts over). A failed run (e.g. out of memory) is recorded in $RESULTS_ROOT/failed.txt and the suite moves on.
# Disk: each run keeps one checkpoint (last.pt, saved at the final epoch); test metrics and images use it.
#
# Environment overrides (see common.sh), e.g.
#   SCRIPTS="01_video_attention 03_hippocampus" bash run_all.sh
#   VIDEO_EPOCHS=100 HIPPO_EPOCHS=300 UNETR_SIZE=small bash run_all.sh
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/common.sh"

SCRIPTS=${SCRIPTS:-"01_video_attention 02_video_fine_tokens 03_hippocampus 04_spleen 05_cla_ablations"}
LOG_DIR=$RESULTS_ROOT/logs
mkdir -p "$LOG_DIR"
[ -f "$RESULTS_ROOT/failed.txt" ] && mv "$RESULTS_ROOT/failed.txt" "$RESULTS_ROOT/failed.previous.txt"

echo "=== 3D experiments on $(hostname), started $(date)"
echo "=== repo $REPO, python $PY, data $DATA_ROOT, device $DEVICE, results $RESULTS_ROOT"
echo "=== video: $VIDEO_EPOCHS epochs (fine tokens $VIDEO_EPOCHS_FINE), batch $VIDEO_BATCH, dim $VIDEO_DIM, depth $VIDEO_DEPTH, test $TEST_SET"
echo "=== hippocampus: $HIPPO_EPOCHS epochs, batch $HIPPO_BATCH; spleen: $SPLEEN_EPOCHS epochs, batch $SPLEEN_BATCH; UNETR $UNETR_SIZE"
[ "$DEVICE" = cuda ] && { nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true; }
check_env || exit 1
df -h "$RESULTS_ROOT" | tail -n 1 | awk '{print "=== free disk space where results go: " $4}'

STATUS=()
SECONDS=0
for script in $SCRIPTS; do
  echo
  echo "################ $script: started $(date)"
  start=$SECONDS
  if bash "$HERE/$script.sh" 2>&1 | tee "$LOG_DIR/$script.log"; then
    result="ok"
  else
    result="some runs failed"
  fi
  elapsed=$((SECONDS - start))
  STATUS+=("$(printf '%-22s %-17s %3dh %02dm' "$script" "$result" $((elapsed / 3600)) $((elapsed % 3600 / 60)))")
  echo "################ $script: $result after $((elapsed / 3600))h $((elapsed % 3600 / 60))m"
done

echo
echo "################ All scripts finished $(date), total $((SECONDS / 3600))h $((SECONDS % 3600 / 60))m"
printf '%s\n' "${STATUS[@]}"
"$PY" experiments/summarize.py "$RESULTS_ROOT" && echo "Tables: $RESULTS_ROOT/summary.md, $RESULTS_ROOT/all_results.csv"
if [ -s "$RESULTS_ROOT/failed.txt" ]; then
  echo "Failed runs (rerun run_all.sh to retry them; finished runs are skipped):"
  cat "$RESULTS_ROOT/failed.txt"
fi
echo "Logs per script: $LOG_DIR"
