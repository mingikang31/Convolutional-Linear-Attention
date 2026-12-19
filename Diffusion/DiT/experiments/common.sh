# Shared settings for the DiT attention experiments. Sourced by each script, not run on its own.
#
# Every setting can be overridden from the environment, e.g.
#   EPOCHS=1000 BATCH=64 bash experiments/03_dit_b2_cla.sh > ~/dit_03.log 2>&1 &
#
# Defaults match dit_script_3.sh (DiT-B/2, 3000 epochs, 256 px, Imagenette2) except the batch: 64 instead of 128,
# so every attention fits on an A100 40GB (MHLA ran out of memory at 128). The evaluation matches
# dit_eval_script1.sh (10K samples, cfg 1.5, 250 steps), and the metrics go to the same folder, so the summary
# table lists every run; compare attentions among the batch-64 runs (01_dit_b2_mha is their baseline).
#
# Layout:
#   $RESULTS_ROOT/<script>_<epochs>ep_<size>px_<batch>bs/<NNN>-<model>/   train.py output: log.txt,
#                                       checkpoints/final_save.pt (+ <step>.pt with CKPT_EVERY), images/
#   $EVAL_OUT/<script>_<epochs>ep_ema_cfg<cfg>/                           metrics.json, run_info.json
#
# Disk (storage is limited): only final_save.pt is kept by default (CKPT_EVERY=0; ~2 GB for B/2 with the
# optimizer state). The 10K-sample .npz (~2 GB) is deleted once metrics.json is written (KEEP_NPZ=1 keeps it).

REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
DIT_DIR=$REPO/Diffusion/DiT
VENV=${VENV:-$HOME/dit-venv}                              # training and sampling
EVAL_PY=${EVAL_PY:-$HOME/dit-eval-venv/bin/python}        # ADM evaluator (evaluate_metrics.py)
DATA_PATH=${DATA_PATH:-$HOME/imagenette2/train}
NUM_CLASSES=${NUM_CLASSES:-10}

# ---------------------------------------------------------------- training
EPOCHS=${EPOCHS:-3000}           # 147 steps per epoch at batch 64 -> ~441K steps
BATCH=${BATCH:-64}
IMAGE_SIZE=${IMAGE_SIZE:-256}    # train.py only accepts 256 or 512
NUM_WORKERS=${NUM_WORKERS:-4}
LOG_EVERY=${LOG_EVERY:-100}
CKPT_EVERY=${CKPT_EVERY:-0}      # 0 = only final_save.pt; e.g. 50000 for intermediate checkpoints (~2 GB each)
RESULTS_ROOT=${RESULTS_ROOT:-$DIT_DIR/results_experiments}

# ---------------------------------------------------------------- sampling (image grids)
GRID_CFG_SCALE=${GRID_CFG_SCALE:-4.0}
SAMPLING_STEPS=${SAMPLING_STEPS:-250}

# ---------------------------------------------------------------- evaluation (DiT paper metrics)
NUM_SAMPLES=${NUM_SAMPLES:-10000}   # the Imagenette train reference has 9,469 images
CFG_SCALE=${CFG_SCALE:-1.5}
PER_PROC_BATCH=${PER_PROC_BATCH:-64}
REF_NPZ=${REF_NPZ:-$DIT_DIR/eval/ref_imagenette_train_256.npz}   # inside the repo (Diffusion/DiT/eval/, git-ignored)
EVAL_OUT=${EVAL_OUT:-$DIT_DIR/eval/dit_eval_1}
KEEP_NPZ=${KEEP_NPZ:-0}

# Without this, DiT-B/2 at batch 128 crashes with CUDA out-of-memory after ~40 steps: memory gets fragmented
# in the VAE encoder. This only changes how PyTorch allocates GPU memory, not the training itself.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$DIT_DIR"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
mkdir -p "$RESULTS_ROOT" "$EVAL_OUT"

latest_finished_run() {  # newest experiment folder of $1 (results dir) whose training finished, or nothing
  ls -d "$1"/*/checkpoints/final_save.pt 2>/dev/null | sort | tail -n 1 | sed 's|/checkpoints/final_save.pt$||' || true
}
