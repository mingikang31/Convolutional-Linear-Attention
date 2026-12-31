# Shared settings and helpers for the 3D experiment scripts. Sourced by them, not run on its own.
#
# Every setting can be overridden from the environment, e.g.
#   VIDEO_EPOCHS=100 HIPPO_EPOCHS=300 bash run_all.sh
#
# Layout (results are keyed by task and configuration name, not by script, so a configuration that appears in
# several scripts is trained and evaluated once):
#   $RESULTS_ROOT/<task>/<name>/<NNN>-.../   one run: log.txt, args.json, history.json, last.pt (the only
#                                            checkpoint, saved at the final epoch, to save disk), and from it
#                                            metrics.json (test split) and vis_test.png
#   $RESULTS_ROOT/groups/<script>.txt        the configurations of each script, in order (for the tables)
#   $RESULTS_ROOT/summary.md, all_results.csv  tables (summarize.py)
#   $RESULTS_ROOT/failed.txt                 runs that failed (out of memory, download error, ...)
#   $RESULTS_ROOT/logs/<script>.log          full output of each script (run_all.sh)
#
# Tasks: mmnist (Moving MNIST video prediction, train_video.py), hippocampus and spleen (Medical Segmentation
# Decathlon Task04 / Task09, train_seg.py).

REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
PY=${PY:-/home/exouser/dit-venv/bin/python}       # any Python with torch and torchvision
[ -x "$PY" ] || PY=$(command -v python3)
DATA_ROOT=${DATA_ROOT:-$HOME/3d_data}             # MNIST, MovingMNIST, Task04_Hippocampus, Task09_Spleen
DEVICE=${DEVICE:-cuda}
NUM_WORKERS=${NUM_WORKERS:-8}
SAVE_VIS=${SAVE_VIS:-6}
HALF_CKPT=${HALF_CKPT:-0}                         # 1: after its evaluation, store a new run's last.pt in fp16
EXTRA_ARGS=${EXTRA_ARGS:-}                        # added to every training call, e.g. "--eval-every 50"
VIDEO_ARGS=${VIDEO_ARGS:-}                        # added to train_video.py calls, e.g. "--val-size 500"
SEG_ARGS=${SEG_ARGS:-}                            # added to train_seg.py calls, e.g. "--sw-overlap 0.25"

# Moving MNIST: 10,000 generated sequences per epoch (625 steps at batch 16)
VIDEO_EPOCHS=${VIDEO_EPOCHS:-200}
VIDEO_EPOCHS_FINE=${VIDEO_EPOCHS_FINE:-100}       # 02_video_fine_tokens (10,240 positions)
VIDEO_BATCH=${VIDEO_BATCH:-16}
VIDEO_DIM=${VIDEO_DIM:-256}
VIDEO_DEPTH=${VIDEO_DEPTH:-8}
TEST_SET=${TEST_SET:-official}                    # official (mnist_test_seq.npy, 10k) or generated
# Hippocampus: 182 training cases, one 48x64x48 crop each per epoch
HIPPO_EPOCHS=${HIPPO_EPOCHS:-500}
HIPPO_BATCH=${HIPPO_BATCH:-8}
# Spleen: 29 training cases, four 96^3 crops each per epoch
SPLEEN_EPOCHS=${SPLEEN_EPOCHS:-300}
SPLEEN_BATCH=${SPLEEN_BATCH:-2}
UNETR_SIZE=${UNETR_SIZE:-base}                    # base = the UNETR paper (ViT-B, 12 layers, 768 wide)

HERE3D=$REPO/3D-problems
RESULTS_ROOT=${RESULTS_ROOT:-$HERE3D/results/experiments}

cd "$HERE3D"
mkdir -p "$RESULTS_ROOT/groups"

check_env() {
  "$PY" - "$DEVICE" <<'EOF'
import sys, torch, torchvision
print(f"python {sys.version.split()[0]}, torch {torch.__version__}, torchvision {torchvision.__version__}")
if sys.argv[1] == "cuda":
    if not torch.cuda.is_available():
        sys.exit("CUDA is not available to PyTorch (set DEVICE=cpu to run anyway)")
    print(f"GPU: {torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB")
try:
    import nibabel  # noqa: F401
    print("nibabel found")
except ImportError:
    print("nibabel not found: the built-in NIfTI-1 reader is used")
EOF
}

latest_run() {  # newest run folder of a configuration that has last.pt, or nothing
  ls -d "$1"/*/last.pt 2>/dev/null | sort | tail -n 1 | sed 's|/last.pt$||' || true
}

record_failure() {
  echo "$(date '+%Y-%m-%d %H:%M:%S')  $1" >> "$RESULTS_ROOT/failed.txt"
  echo "!!! FAILED: $1 (see the output above; continuing with the next run)"
}

task_args() {  # the training command and task settings for a task
  case $1 in
    mmnist) echo "train_video.py --epochs $VIDEO_EPOCHS --batch-size $VIDEO_BATCH --dim $VIDEO_DIM --depth $VIDEO_DEPTH --test-set $TEST_SET $VIDEO_ARGS" ;;
    mmnist_fine) echo "train_video.py --epochs $VIDEO_EPOCHS_FINE --batch-size $VIDEO_BATCH --dim $VIDEO_DIM --depth $VIDEO_DEPTH --test-set $TEST_SET --tubelet 1 2 2 $VIDEO_ARGS" ;;
    hippocampus) echo "train_seg.py --task hippocampus --epochs $HIPPO_EPOCHS --batch-size $HIPPO_BATCH --unetr-size $UNETR_SIZE $SEG_ARGS" ;;
    spleen) echo "train_seg.py --task spleen --epochs $SPLEEN_EPOCHS --batch-size $SPLEEN_BATCH --unetr-size $UNETR_SIZE $SEG_ARGS" ;;
    *) echo "unknown task $1" >&2; return 1 ;;
  esac
}

# run_one GROUP TASK NAME FLAGS: train if no finished run exists, then evaluate on the test split if not done.
# (train_*.py evaluates right after training; --eval-only covers a run whose evaluation did not finish.)
run_one() {
  local group=$1 task=$2 name=$3 flags=$4
  local results_dir=$RESULTS_ROOT/$task/$name
  local run_dir base=() extra=() script eval_extra=()
  read -r -a base <<< "$(task_args "$task")" || return 1
  script=${base[0]}
  [ "$script" = train_video.py ] && eval_extra=(--test-set "$TEST_SET")
  read -r -a extra <<< "$flags $EXTRA_ARGS"

  run_dir=$(ls -d "$results_dir"/*/metrics.json 2>/dev/null | sort | tail -n 1 | sed 's|/metrics.json$||' || true)
  if [ -n "$run_dir" ]; then      # evaluated: done, even if its last.pt was deleted to save disk
    echo "=== [$group] $task $name: done ($run_dir)"
    return 0
  fi
  run_dir=$(latest_run "$results_dir")
  if [ -z "$run_dir" ]; then
    echo "=== [$group] $task $name: training $flags - $(date '+%H:%M:%S')"
    if ! "$PY" "${base[@]}" \
        --data-root "$DATA_ROOT" \
        --download \
        --num-workers "$NUM_WORKERS" \
        --device "$DEVICE" \
        --save-vis "$SAVE_VIS" \
        ${extra[@]+"${extra[@]}"} \
        --results-dir "$results_dir"; then
      record_failure "$group $task $name: training"
      return 1
    fi
    run_dir=$(latest_run "$results_dir")
  fi
  if [ ! -f "$run_dir/metrics.json" ]; then
    echo "=== [$group] $task $name: evaluating $run_dir/last.pt on the test split"
    if ! "$PY" "$script" --eval-only --ckpt "$run_dir/last.pt" --data-root "$DATA_ROOT" \
        --num-workers "$NUM_WORKERS" --device "$DEVICE" --save-vis "$SAVE_VIS" ${eval_extra[@]+"${eval_extra[@]}"}; then
      record_failure "$group $task $name: evaluation"
      return 1
    fi
  fi
  if [ "$HALF_CKPT" = 1 ]; then      # finished runs returned above, so this only touches the run just evaluated
    "$PY" "$REPO/Segmentation/experiments/halve_ckpt.py" "$run_dir/last.pt" || echo "could not halve $run_dir/last.pt (kept as is)"
  fi
}

# run_group GROUP TITLE CONFIG...: every CONFIG ("task|name|flags") in order, then the tables.
# A failed run is recorded and skipped; the return status says whether any failed.
run_group() {
  local group=$1 title=$2 failed=0 entry task name flags
  shift 2
  { echo "# $title"; printf '%s\n' "$@"; } > "$RESULTS_ROOT/groups/$group.txt"
  echo "##### $group: $title ($# configurations)"
  for entry in "$@"; do
    IFS='|' read -r task name flags <<< "$entry"
    run_one "$group" "$task" "$name" "$flags" || failed=$((failed + 1))
  done
  "$PY" experiments/summarize.py "$RESULTS_ROOT" > /dev/null || true
  if [ "$failed" -gt 0 ]; then
    echo "##### $group: $failed run(s) failed, listed in $RESULTS_ROOT/failed.txt"
    return 1
  fi
  echo "##### $group: done (tables: $RESULTS_ROOT/summary.md)"
}
