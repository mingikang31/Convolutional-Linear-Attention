#!/usr/bin/env bash
# Long DiT-B/2 training run on Imagenette2 (10 classes, 9,469 train images), then sampling.
# Uses the original DiT train.py / sample.py unchanged (apart from the --weights flag in sample.py).
#
# Run inside tmux, then detach with Ctrl+b d (don't type `exit`):
#   bash ~/dit_script_3.sh > ~/dit_run_3.log 2>&1 &
#   tail -f ~/dit_run_3.log
#
# Budget (measured: A100 40GB, DiT-B/2, batch 128, ~1.08 steps/sec, peak ~35.6 GB):
#   9,469 images / 128 batch = 73 steps per epoch
#   3000 epochs x 73 = ~219,000 steps  ->  roughly 56 hours (~2.3 days)
# Disk: each checkpoint is about 2 GB. Saving every 50,000 steps gives 4 intermediate
# checkpoints + final = ~10 GB (only ~21 GB was free when this was written).

set -euo pipefail

cd /home/exouser/Convolutional-Linear-Attention/Diffusion/DiT
source /home/exouser/dit-venv/bin/activate

# Without this, DiT-B/2 at batch 128 crashes with CUDA out-of-memory after ~40 steps:
# memory gets fragmented in the VAE encoder (~19 GB reserved but unusable).
# This only changes how PyTorch allocates GPU memory, not the training itself.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True


EPOCHS=3000
BATCH=128
IMAGE_SIZE=256          # train.py only accepts 256 or 512
MODEL=DiT-B/2
MODEL_TAG=${MODEL//\//-}   # DiT-B/2 -> DiT-B-2 (how train.py names the experiment folder)
RESULTS_DIR=./results_imagenette_${MODEL_TAG}_${EPOCHS}_epoch_${IMAGE_SIZE}_size_${BATCH}_batch_size

# ---------------------------------------------------------------- training
torchrun --nnodes=1 --nproc_per_node=1 --standalone train.py \
  --data-path /home/exouser/imagenette2/train \
  --results-dir "$RESULTS_DIR" \
  --model "$MODEL" \
  --image-size "$IMAGE_SIZE" \
  --num-classes 10 \
  --epochs "$EPOCHS" \
  --global-batch-size "$BATCH" \
  --vae ema \
  --num-workers 4 \
  --log-every 100 \
  --ckpt-every 50000

# train.py makes a new numbered folder (000-DiT-B-2, 001-DiT-B-2, ...) on each run: use the newest.
EXP_DIR=$(ls -d "$RESULTS_DIR"/*-"$MODEL_TAG" | sort | tail -n 1)
echo "Experiment folder: $EXP_DIR"

# ---------------------------------------------------------------- sampling
# Final model, EMA weights (best quality after a long run).
python sample.py \
  --model "$MODEL" \
  --vae ema \
  --image-size "$IMAGE_SIZE" \
  --num-classes 10 \
  --cfg-scale 4.0 \
  --num-sampling-steps 250 \
  --seed 0 \
  --weights ema \
  --ckpt "$EXP_DIR/checkpoints/final_save.pt" \
  --save_dir "$EXP_DIR/images/final_ema"

# Every intermediate checkpoint, both weight sets, to see how quality improves over training.
for CKPT in "$EXP_DIR"/checkpoints/[0-9]*.pt; do
  STEP=$(basename "$CKPT" .pt)
  for W in ema model; do
    python sample.py \
      --model "$MODEL" \
      --vae ema \
      --image-size "$IMAGE_SIZE" \
      --num-classes 10 \
      --cfg-scale 4.0 \
      --num-sampling-steps 250 \
      --seed 0 \
      --weights "$W" \
      --ckpt "$CKPT" \
      --save_dir "$EXP_DIR/images/${STEP}_${W}"
  done
done

echo "Sample grids are in $EXP_DIR/images/"

# ---------------------------------------------------------------- evaluation (DiT paper metrics)
# FID, sFID, Inception Score, Precision, Recall of the final EMA model, computed like the DiT paper
# (DiT/evaluate_metrics.py, the ADM evaluator). Same settings as dit_eval_script1.sh, and the results
# go in the same folder, so the summary table compares this run with the DiT-B/4 runs.
#   * 10,000 samples (the Imagenette train reference has 9,469 images), cfg 1.5, 250 sampling steps.
#   * The FIDs are only comparable with each other, not with the DiT paper's numbers.
#   * About 1-2 hours on the GPU. Disk: keeps a ~2 GB .npz (PNG folder is deleted).
EVAL_PY=/home/exouser/dit-eval-venv/bin/python
NUM_SAMPLES=10000
CFG_SCALE=1.5
REF_NPZ=/home/exouser/Convolutional-Linear-Attention/Diffusion/DiT/eval/ref_imagenette_train_256.npz
EVAL_OUT=/home/exouser/Convolutional-Linear-Attention/Diffusion/DiT/eval/dit_eval_1
RUN_DIR=$EVAL_OUT/B2_${EPOCHS}ep_ema_cfg${CFG_SCALE}

if [ ! -f "$REF_NPZ" ]; then
  "$EVAL_PY" evaluate_metrics.py make-ref --image-dir /home/exouser/imagenette2/train --out "$REF_NPZ"
fi
mkdir -p "$RUN_DIR"

torchrun --nnodes=1 --nproc_per_node=1 --standalone sample_ddp.py \
  --model "$MODEL" \
  --ckpt "$EXP_DIR/checkpoints/final_save.pt" \
  --weights ema \
  --image-size "$IMAGE_SIZE" \
  --num-classes 10 \
  --vae ema \
  --cfg-scale "$CFG_SCALE" \
  --num-sampling-steps 250 \
  --num-fid-samples "$NUM_SAMPLES" \
  --per-proc-batch-size 64 \
  --global-seed 0 \
  --sample-dir "$RUN_DIR"

SAMPLE_NPZ=$(ls "$RUN_DIR"/*.npz | head -n 1)
rm -rf "${SAMPLE_NPZ%.npz}"   # PNG folder: same images as the .npz

"$EVAL_PY" evaluate_metrics.py eval "$REF_NPZ" "$SAMPLE_NPZ" --gpu --out "$RUN_DIR/metrics.json"

# Summary table of every evaluated configuration in $EVAL_OUT (includes dit_eval_script1.sh results).
"$EVAL_PY" - "$EVAL_OUT" <<'EOF'
import json, sys, glob, os
print()
print(f"{'configuration':<28}{'FID':>8}{'sFID':>8}{'IS':>8}{'Prec':>8}{'Recall':>8}")
for path in sorted(glob.glob(os.path.join(sys.argv[1], "*", "metrics.json"))):
    r = json.load(open(path))
    name = os.path.basename(os.path.dirname(path))
    print(f"{name:<28}{r['fid']:>8.2f}{r['sfid']:>8.2f}{r['inception_score']:>8.2f}"
          f"{r['precision']:>8.3f}{r['recall']:>8.3f}")
print("\nFID/sFID: lower is better. IS/Precision/Recall: higher is better.")
EOF

echo "Done. Metrics in $RUN_DIR/metrics.json"

# bash ~/dit_script_3.sh > ~/dit_run_3.log 2>&1 &