#!/usr/bin/env bash
# Long DiT-B/4 training run on Imagenette2 (10 classes, 9,469 train images), then sampling.
#
# Run it in the background so it survives a closed terminal:
#   nohup bash ~/dit_script_2.sh > ~/dit_run_2.log 2>&1 &
#   tail -f ~/dit_run_2.log
#
# Budget (measured on the first run: A100 40GB, batch 128, ~1.43 steps/sec):
#   9,469 images / 128 batch = 73 steps per epoch
#   1400 epochs x 73 = ~102,000 steps  ->  roughly 20 hours
# At ~100K steps the EMA weights (decay 0.9999) have fully caught up with the model,
# so the final samples use the EMA weights, which are usually the sharpest.
# A checkpoint is saved every 20,000 steps (~2 hours) so progress can be checked
# while training runs (see the sampling loop at the bottom, or run it by hand).
# Disk: each checkpoint is 2.0 GB, so 10 intermediate + final = ~22 GB.

set -euo pipefail

cd /home/exouser/Convolutional-Linear-Attention/Diffusion/DiT
source /home/exouser/dit-venv/bin/activate

EPOCHS=1400
BATCH=128
IMAGE_SIZE=256          # train.py only accepts 256 or 512
MODEL=DiT-B/4
RESULTS_DIR=./results_imagenette_${EPOCHS}_epoch_${IMAGE_SIZE}_size_${BATCH}_batch_size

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
  --ckpt-every 20000

# train.py makes a new numbered folder (000-DiT-B-4, 001-DiT-B-4, ...) on each run: use the newest.
EXP_DIR=$(ls -d "$RESULTS_DIR"/*-DiT-B-4 | sort | tail -n 1)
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
# Early on (< ~30K steps) only the "model" grids look like images; the "ema" ones catch up later.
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

echo "Done. Sample grids are in $EXP_DIR/images/"
