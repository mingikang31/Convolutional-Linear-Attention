#!/usr/bin/env bash
# Runs every segmentation experiment script in order, on CUB, Oxford-IIIT Pet and Pascal VOC, then writes the
# final report (aggregate_results.py -> $EVAL_ROOT/report/report.md, all_results.csv). One command, then wait:
#
#   tmux new -s seg
#   bash ~/Convolutional-Linear-Attention/Segmentation/experiments/run_all.sh 2>&1 | tee ~/seg_experiments.log
#   (detach with Ctrl+b d; reattach with tmux attach -t seg)
#
# Scripts (each also runs on its own, e.g. bash experiments/02_conv_replace.sh):
#   01_baselines         classic models without attention, SegFormer-B1
#   02_conv_replace      convolutions replaced by attention (none / mha / mhla / cla / kvt / convnn in the slot)
#   03_attention_insert  attention added after the convolutions
#   04_segformer         SegFormer B0 / B1 / B2 with interchangeable attention
#   05_cla_ablations     CLA feature map, blocks, local branch, K/V stride, heads, depth, backend
#   06_resolution        512 px training
# Second round (not in the default list; run with test_scripts_flick/run_flick_and_seeds.sh):
#   07_flick             FLICK in the four configurations of the diffusion and 3D runs
#   08_flick_seeds       seeds 1 and 2 of FLICK in SegFormer-B2 and PSPNet
#   09_flick_512         FLICK at 512 px (SegFormer-B1)
#   10_seeds             seeds 1 and 2 of SegFormer-B2 and PSPNet with softmax and CLA, and of the original PSPNet
# Third round (run with test_scripts_sameinit/run_new_ablations.sh):
#   11_mixffn            MixFFN (3x3 depthwise conv in the FFN) in the replaced stages: none / mha / mhla / cla, 3 seeds
#   12_dynkernel_local   CLA with a 3x3 dynamic kernel + 3x3 local branch, and each alone, 3 seeds
#   13_replace_seeds     seeds of the replace-mode baselines of 11 and 12 (U-Net levels 2 and 3, PSPNet)
#
# Safe to stop and restart: finished runs (last.pt present) and finished evaluations (metrics.json present)
# are skipped, so a restart resumes with the first unfinished run (an interrupted run starts over).
# A failed run (e.g. out of memory) is recorded in $EVAL_ROOT/failed.txt and the suite moves on.
# Disk: each run keeps one checkpoint (last.pt, saved at the final epoch); evaluation and vis_test.png use it.
#
# Environment overrides (see common.sh), e.g.
#   SCRIPTS="01_baselines 02_conv_replace" DATASETS="cub pets" bash run_all.sh
#   EPOCHS=30 BATCH=32 NUM_WORKERS=16 bash run_all.sh
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/common.sh"

SCRIPTS=${SCRIPTS:-"01_baselines 02_conv_replace 03_attention_insert 04_segformer 05_cla_ablations 06_resolution"}
LOG_DIR=$EVAL_ROOT/logs
mkdir -p "$LOG_DIR"
[ -f "$EVAL_ROOT/failed.txt" ] && mv "$EVAL_ROOT/failed.txt" "$EVAL_ROOT/failed.previous.txt"

echo "=== Segmentation experiments on $(hostname), started $(date)"
echo "=== repo $REPO, python $PY, data $DATA_ROOT, datasets: $DATASETS"
echo "=== epochs cub/pets/voc $EPOCHS_CUB/$EPOCHS_PETS/$EPOCHS_VOC, batch $BATCH, ${IMAGE_SIZE} px, device $DEVICE"
echo "=== results $RESULTS_ROOT, evaluation $EVAL_ROOT"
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
"$PY" experiments/summarize.py "$EVAL_ROOT" > /dev/null && echo "Tables per script: $EVAL_ROOT/summary.md"
echo
"$PY" aggregate_results.py --roots "$EVAL_ROOT" --out "$EVAL_ROOT/report" || echo "aggregate_results.py failed"
if [ -s "$EVAL_ROOT/failed.txt" ]; then
  echo "Failed runs (rerun run_all.sh to retry them; finished runs are skipped):"
  cat "$EVAL_ROOT/failed.txt"
fi
echo "Logs per script: $LOG_DIR"
