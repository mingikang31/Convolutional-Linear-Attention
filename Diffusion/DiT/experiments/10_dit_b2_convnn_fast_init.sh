#!/usr/bin/env bash
# 10_init - DiT-B/2 with ConvNN attention, fused Triton kernels, same attention init as softmax and MHLA
#
# The same layer as 08_init with the Triton kernels of Module/FastConvNN.py. Needs triton in the venv
# (pip install triton); the script stops at the start if it is missing.
#
# 10 with --attn-init fused: Q/K/V start at the same weight scale as the fused qkv layer of 01, 02 and 07
# (fixed_errors.md, section 8). Compare with 08_dit_b2_convnn_init.
#
# Trains on Imagenette2 (10 classes, 9,469 train images), samples image grids, then computes the DiT paper
# metrics (FID, sFID, Inception Score, Precision, Recall) like dit_eval_script1.sh and prints the summary table
# of every evaluated run. Settings and paths: common.sh (override from the environment, e.g. EPOCHS=1000).
#
# Run inside tmux, then detach with Ctrl+b d (don't type `exit`):
#   bash ~/Convolutional-Linear-Attention/Diffusion/DiT/experiments/10_dit_b2_convnn_fast_init.sh > ~/dit_10_dit_b2_convnn_fast_init.log 2>&1 &
#   tail -f ~/dit_10_dit_b2_convnn_fast_init.log
#
# Budget: not measured. Like softmax attention this layer builds the full 256 x 256 score matrix, and the
# top-k selection and neighbor gathering add time and memory on top: expect it to be slower than mha.
# Batch 64 (common.sh); if it still runs out of memory, lower it, e.g. BATCH=32.
# Check steps/s in the log after ~1000 steps.
# Disk: final_save.pt only (~2 GB); the 10K-sample .npz is deleted after the metrics (see common.sh).
# Rerunning skips what is done: a finished training run (final_save.pt) and an existing metrics.json.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

NAME=10_dit_b2_convnn_fast_init
MODEL=DiT-B/2
ATTN_ARGS=(--attention convnn-fast --attn-convnn-k 9 --attn-init fused)
if ! python -c "import triton" 2>/dev/null; then
  echo "convnn-fast needs triton: $VENV/bin/pip install triton" >&2
  exit 1
fi

MODEL_TAG=${MODEL//\//-}   # DiT-B/2 -> DiT-B-2 (how train.py names the experiment folder)
RESULTS_DIR=$RESULTS_ROOT/${NAME}_${EPOCHS}ep_${IMAGE_SIZE}px_${BATCH}bs
echo "=== $NAME: $MODEL ${ATTN_ARGS[*]}, $EPOCHS epochs, batch $BATCH, ${IMAGE_SIZE} px - $(date)"

# ---------------------------------------------------------------- training
EXP_DIR=$(latest_finished_run "$RESULTS_DIR")
if [ -z "$EXP_DIR" ]; then
  torchrun --nnodes=1 --nproc_per_node=1 --standalone train.py \
    --data-path "$DATA_PATH" \
    --results-dir "$RESULTS_DIR" \
    --model "$MODEL" \
    "${ATTN_ARGS[@]}" \
    --image-size "$IMAGE_SIZE" \
    --num-classes "$NUM_CLASSES" \
    --epochs "$EPOCHS" \
    --global-batch-size "$BATCH" \
    --vae ema \
    --num-workers "$NUM_WORKERS" \
    --log-every "$LOG_EVERY" \
    --ckpt-every "$CKPT_EVERY"
  # train.py makes a new numbered folder (000-$MODEL_TAG, 001-$MODEL_TAG, ...) on each run: use the newest.
  EXP_DIR=$(latest_finished_run "$RESULTS_DIR")
else
  echo "=== Already trained, skipping training (delete $EXP_DIR/checkpoints/final_save.pt to retrain)"
fi
echo "Experiment folder: $EXP_DIR"

# ---------------------------------------------------------------- sampling
# sample.py rebuilds the attention from the checkpoint's args, so only the model name is passed.
# Final model, EMA weights.
python sample.py \
  --model "$MODEL" \
  --vae ema \
  --image-size "$IMAGE_SIZE" \
  --num-classes "$NUM_CLASSES" \
  --cfg-scale "$GRID_CFG_SCALE" \
  --num-sampling-steps "$SAMPLING_STEPS" \
  --seed 0 \
  --weights ema \
  --ckpt "$EXP_DIR/checkpoints/final_save.pt" \
  --save_dir "$EXP_DIR/images/final_ema"

# Intermediate checkpoints (only with CKPT_EVERY > 0), both weight sets, to see how quality improves.
for CKPT in "$EXP_DIR"/checkpoints/[0-9]*.pt; do
  [ -e "$CKPT" ] || continue
  STEP=$(basename "$CKPT" .pt)
  for W in ema model; do
    python sample.py \
      --model "$MODEL" \
      --vae ema \
      --image-size "$IMAGE_SIZE" \
      --num-classes "$NUM_CLASSES" \
      --cfg-scale "$GRID_CFG_SCALE" \
      --num-sampling-steps "$SAMPLING_STEPS" \
      --seed 0 \
      --weights "$W" \
      --ckpt "$CKPT" \
      --save_dir "$EXP_DIR/images/${STEP}_${W}"
  done
done

echo "Sample grids are in $EXP_DIR/images/"

# ---------------------------------------------------------------- evaluation (DiT paper metrics)
# Final EMA model: $NUM_SAMPLES samples, cfg $CFG_SCALE, $SAMPLING_STEPS sampling steps, against the Imagenette
# train reference. The FIDs are only comparable with each other, not with the DiT paper's numbers.
RUN_DIR=$EVAL_OUT/${NAME}_${EPOCHS}ep_ema_cfg${CFG_SCALE}

if [ -f "$RUN_DIR/metrics.json" ]; then
  echo "=== Already evaluated: $RUN_DIR/metrics.json"
else
  if [ ! -f "$REF_NPZ" ]; then
    mkdir -p "$(dirname "$REF_NPZ")"
    "$EVAL_PY" evaluate_metrics.py make-ref --image-dir "$DATA_PATH" --out "$REF_NPZ"
  fi
  mkdir -p "$RUN_DIR"

  torchrun --nnodes=1 --nproc_per_node=1 --standalone sample_ddp.py \
    --model "$MODEL" \
    --ckpt "$EXP_DIR/checkpoints/final_save.pt" \
    --weights ema \
    --image-size "$IMAGE_SIZE" \
    --num-classes "$NUM_CLASSES" \
    --vae ema \
    --cfg-scale "$CFG_SCALE" \
    --num-sampling-steps "$SAMPLING_STEPS" \
    --num-fid-samples "$NUM_SAMPLES" \
    --per-proc-batch-size "$PER_PROC_BATCH" \
    --global-seed 0 \
    --sample-dir "$RUN_DIR"

  SAMPLE_NPZ=$(ls "$RUN_DIR"/*.npz | head -n 1)
  rm -rf "${SAMPLE_NPZ%.npz}"   # PNG folder: same images as the .npz

  "$EVAL_PY" evaluate_metrics.py eval "$REF_NPZ" "$SAMPLE_NPZ" --gpu --out "$RUN_DIR/metrics.json"
  [ "$KEEP_NPZ" = 1 ] || rm -f "$SAMPLE_NPZ"
fi

# run_info.json tells summarize.py which model, attention and training log belong to these metrics.
"$EVAL_PY" - "$RUN_DIR/run_info.json" "$NAME" "$MODEL" "${ATTN_ARGS[*]}" "$EPOCHS" "$BATCH" "$EXP_DIR" <<'EOF'
import json, sys
out, name, model, attention, epochs, batch, exp_dir = sys.argv[1:]
json.dump({"name": name, "model": model, "attention": attention, "epochs": int(epochs), "batch": int(batch),
           "exp_dir": exp_dir}, open(out, "w"), indent=2)
EOF

# ---------------------------------------------------------------- summary
# Every evaluated configuration in $EVAL_OUT (includes dit_script_3.sh and dit_eval_script1.sh results).
"$EVAL_PY" experiments/summarize.py "$EVAL_OUT"

echo "Done. Metrics in $RUN_DIR/metrics.json, sample grids in $EXP_DIR/images/"
