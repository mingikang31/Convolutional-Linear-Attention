# Shared settings and helpers for the experiment scripts. Sourced by them, not run on its own.
#
# Every setting can be overridden from the environment, e.g.
#   DATASETS="cub pets" EPOCHS=30 bash run_all.sh
#
# Layout (results are keyed by dataset and configuration name, not by script, so a configuration that appears
# in several scripts, such as the plain U-Net reference, is trained and evaluated once):
#   $RESULTS_ROOT/<dataset>/<name>/<NNN>-.../   train.py output: log.txt, history.json, last.pt
#                                               (one checkpoint per run, saved at the final epoch, to save disk:
#                                               train.py --no-save-best; evaluation and images use last.pt)
#   $EVAL_ROOT/<dataset>/<name>/                evaluate.py output: metrics.json, vis_test.png
#   $EVAL_ROOT/groups/<script>.txt              the configurations of each script, in order (for the tables)
#   $EVAL_ROOT/summary.md, summary.csv          summary tables (summarize.py)
#   $EVAL_ROOT/failed.txt                       runs that failed (out of memory, download error, ...)
#   $EVAL_ROOT/logs/<script>.log                full output of each script (run_all.sh)

REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
PY=${PY:-/home/exouser/dit-venv/bin/python}       # any Python with torch, torchvision, timm
[ -x "$PY" ] || PY=$(command -v python3)
DATA_ROOT=${DATA_ROOT:-$HOME/seg_data}
DATASETS=${DATASETS:-"cub pets voc"}
DEVICE=${DEVICE:-cuda}
# Epochs per dataset: CUB (5.4K training images) and Pets (3.3K) get about the same number of steps;
# VOC (1.3K) gets more epochs. EPOCHS sets all three.
EPOCHS_CUB=${EPOCHS_CUB:-${EPOCHS:-50}}
EPOCHS_PETS=${EPOCHS_PETS:-${EPOCHS:-80}}
EPOCHS_VOC=${EPOCHS_VOC:-${EPOCHS:-100}}
BATCH=${BATCH:-16}
IMAGE_SIZE=${IMAGE_SIZE:-256}
LR=${LR:-3e-4}
NUM_WORKERS=${NUM_WORKERS:-8}
SAVE_VIS=${SAVE_VIS:-8}                           # columns in vis_test.png
EXTRA_TRAIN_ARGS=${EXTRA_TRAIN_ARGS:-}            # added to every train.py call, e.g. "--eval-every 10"
HALF_CKPT=${HALF_CKPT:-0}                         # 1: after its evaluation, store a run's last.pt in fp16 (half the disk)
ONLY=${ONLY:-}                                    # bash regex on config names, e.g. ONLY=_mha runs only softmax configs

SEG_DIR=$REPO/Segmentation
RESULTS_ROOT=${RESULTS_ROOT:-$SEG_DIR/results/experiments}
EVAL_ROOT=${EVAL_ROOT:-$SEG_DIR/eval/experiments}

cd "$SEG_DIR"
mkdir -p "$RESULTS_ROOT" "$EVAL_ROOT/groups"

epochs_for() {
  case $1 in
    cub) echo "$EPOCHS_CUB" ;;
    pets) echo "$EPOCHS_PETS" ;;
    voc) echo "$EPOCHS_VOC" ;;
    *) echo "unknown dataset $1" >&2; return 1 ;;
  esac
}

check_env() {
  "$PY" - "$DEVICE" <<'EOF'
import sys, torch, torchvision, timm
print(f"python {sys.version.split()[0]}, torch {torch.__version__}, torchvision {torchvision.__version__}, timm {timm.__version__}")
if sys.argv[1] == "cuda":
    if not torch.cuda.is_available():
        sys.exit("CUDA is not available to PyTorch (set DEVICE=cpu to run anyway)")
    print(f"GPU: {torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB")
try:
    import triton  # noqa: F401
    print("triton found: convnn-fast runs are included")
except ImportError:
    print("triton not found: convnn-fast runs are skipped")
EOF
}

have_triton() {
  [ "$DEVICE" = cuda ] && "$PY" -c "import triton" 2>/dev/null
}

latest_run() {  # newest finished run folder of a configuration, or nothing
  ls -d "$1"/*/last.pt 2>/dev/null | sort | tail -n 1 | sed 's|/last.pt$||' || true
}

record_failure() {
  echo "$(date '+%Y-%m-%d %H:%M:%S')  $1" >> "$EVAL_ROOT/failed.txt"
  echo "!!! FAILED: $1 (see the output above; continuing with the next run)"
}

# run_one GROUP DATASET NAME MODEL FLAGS: train if no finished run exists, then evaluate if not done yet.
run_one() {
  local group=$1 dataset=$2 name=$3 model=$4 flags=$5
  local results_dir=$RESULTS_ROOT/$dataset/$name
  local eval_dir=$EVAL_ROOT/$dataset/$name
  local epochs run_dir extra=()
  epochs=$(epochs_for "$dataset")
  read -r -a extra <<< "$flags $EXTRA_TRAIN_ARGS"

  run_dir=$(latest_run "$results_dir")
  if [ -z "$run_dir" ]; then
    echo "=== [$group] $dataset $name: training $model $flags ($epochs epochs) - $(date '+%H:%M:%S')"
    if ! "$PY" train.py \
        --dataset "$dataset" \
        --data-root "$DATA_ROOT" \
        --download \
        --image-size "$IMAGE_SIZE" \
        --epochs "$epochs" \
        --batch-size "$BATCH" \
        --lr "$LR" \
        --num-workers "$NUM_WORKERS" \
        --device "$DEVICE" \
        --no-save-best \
        --model "$model" \
        ${extra[@]+"${extra[@]}"} \
        --results-dir "$results_dir"; then
      record_failure "$group $dataset $name: training"
      return 1
    fi
    run_dir=$(latest_run "$results_dir")
  else
    echo "=== [$group] $dataset $name: already trained ($run_dir)"
  fi

  if [ -f "$eval_dir/metrics.json" ]; then
    echo "=== [$group] $dataset $name: already evaluated"
    return 0
  fi
  echo "=== [$group] $dataset $name: evaluating on the test split"
  if ! "$PY" evaluate.py \
      --ckpt "$run_dir/last.pt" \
      --out "$eval_dir/metrics.json" \
      --save-vis "$SAVE_VIS" \
      --num-workers "$NUM_WORKERS" \
      --device "$DEVICE"; then
    record_failure "$group $dataset $name: evaluation"
    return 1
  fi
  if [ "$HALF_CKPT" = 1 ]; then
    "$PY" experiments/halve_ckpt.py "$run_dir/last.pt" || echo "could not halve $run_dir/last.pt (kept as is)"
  fi
}

# run_group GROUP TITLE CONFIG...: every CONFIG ("name|model|flags") on every dataset, then the group's tables.
# A failed run is recorded and skipped; the return status says whether any failed.
run_group() {
  local group=$1 title=$2 failed=0 dataset entry name model flags
  shift 2
  if [ -n "$ONLY" ]; then
    local kept=()
    for entry in "$@"; do [[ ${entry%%|*} =~ $ONLY ]] && kept+=("$entry"); done
    if [ ${#kept[@]} -eq 0 ]; then echo "##### $group: no configuration matches ONLY=$ONLY"; return 0; fi
    set -- "${kept[@]}"
  fi
  { echo "# $title"; printf '%s\n' "$@"; } > "$EVAL_ROOT/groups/$group.txt"
  echo "##### $group: $title"
  echo "##### datasets: $DATASETS; $(( $# )) configurations each"
  for dataset in $DATASETS; do
    for entry in "$@"; do
      IFS='|' read -r name model flags <<< "$entry"
      run_one "$group" "$dataset" "$name" "$model" "$flags" || failed=$((failed + 1))
    done
  done
  "$PY" experiments/summarize.py "$EVAL_ROOT" "$group" || true
  if [ "$failed" -gt 0 ]; then
    echo "##### $group: $failed run(s) failed, listed in $EVAL_ROOT/failed.txt"
    return 1
  fi
  echo "##### $group: done"
}
