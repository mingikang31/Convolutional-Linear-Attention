#!/usr/bin/env bash
#SBATCH --job-name=unet-test-run
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=unet_test_run_%j.log
#
# Short test run of a plain U-Net (no attention) on one GPU: checks the environment, downloads the dataset
# if needed, trains for a few epochs, evaluates on the test split, and prints a summary. Use it to confirm a
# node works (data, CUDA, memory, speed) before launching seg_script_1.sh.
#
# Plain server node (e.g. Jetstream), inside tmux:
#   bash ~/Convolutional-Linear-Attention/Segmentation/test_run/unet_test_run.sh 2>&1 | tee ~/unet_test_run.log
# SLURM cluster (the #SBATCH lines above are ignored by plain bash):
#   sbatch ~/Convolutional-Linear-Attention/Segmentation/test_run/unet_test_run.sh
#
# Settings can be overridden from the environment, e.g.
#   DATASET=pets EPOCHS=10 BATCH=32 bash unet_test_run.sh
#
# Expected on an A100, CUB at 256 px, batch 16: a few minutes per epoch including validation; the first run
# also downloads CUB (~1.2 GB). Results: $REPO/Segmentation/results/test_run/<NNN>-<dataset>-unet-none/
# (log.txt, history.json, best.pt, last.pt, test_metrics.json, vis_test.png).

set -euo pipefail

REPO=${REPO:-$HOME/Convolutional-Linear-Attention}
PY=${PY:-/home/exouser/dit-venv/bin/python}       # any Python with torch, torchvision, timm
DATA_ROOT=${DATA_ROOT:-$HOME/seg_data}
DATASET=${DATASET:-cub}                           # cub | pets | voc
EPOCHS=${EPOCHS:-5}
BATCH=${BATCH:-16}
IMAGE_SIZE=${IMAGE_SIZE:-256}
NUM_WORKERS=${NUM_WORKERS:-8}

SEG_DIR=$REPO/Segmentation
RESULTS_DIR=$SEG_DIR/results/test_run
cd "$SEG_DIR"

# ---------------------------------------------------------------- environment check
echo "=== Environment ($(hostname), $(date))"
nvidia-smi --query-gpu=name,memory.used,memory.total,driver_version --format=csv,noheader || true
"$PY" - <<'EOF'
import sys, torch, torchvision, timm
print(f"python {sys.version.split()[0]}, torch {torch.__version__}, torchvision {torchvision.__version__}, timm {timm.__version__}")
if not torch.cuda.is_available():
    sys.exit("CUDA is not available to PyTorch: this test run needs a GPU")
print(f"GPU: {torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB, "
      f"bf16 supported: {torch.cuda.is_bf16_supported()}")
EOF

# ---------------------------------------------------------------- training
echo "=== Training U-Net (no attention) on $DATASET: $EPOCHS epochs, batch $BATCH, ${IMAGE_SIZE} px"
SECONDS=0
"$PY" train.py \
  --dataset "$DATASET" \
  --data-root "$DATA_ROOT" \
  --download \
  --model unet \
  --attention none \
  --image-size "$IMAGE_SIZE" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH" \
  --warmup-epochs 1 \
  --eval-every 1 \
  --log-every 50 \
  --num-workers "$NUM_WORKERS" \
  --device cuda \
  --results-dir "$RESULTS_DIR"
TRAIN_SECONDS=$SECONDS

# train.py makes a new numbered folder per run: use the newest.
EXP_DIR=$(ls -d "$RESULTS_DIR"/*-"$DATASET"-unet-none | sort | tail -n 1)

# ---------------------------------------------------------------- evaluation
echo "=== Evaluating $EXP_DIR/best.pt on the $DATASET test split"
SECONDS=0
"$PY" evaluate.py \
  --ckpt "$EXP_DIR/best.pt" \
  --out "$EXP_DIR/test_metrics.json" \
  --save-vis 8 \
  --num-workers "$NUM_WORKERS" \
  --device cuda
EVAL_SECONDS=$SECONDS

# ---------------------------------------------------------------- summary
"$PY" - "$EXP_DIR" "$TRAIN_SECONDS" "$EVAL_SECONDS" <<'EOF'
import json, os, sys
exp_dir, train_s, eval_s = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
history = json.load(open(os.path.join(exp_dir, "history.json")))
test = json.load(open(os.path.join(exp_dir, "test_metrics.json")))
print("\n=== Summary")
print(f"{'epoch':>6}{'val mIoU':>10}{'val fg IoU':>12}")
for h in history:
    fg = f"{h['fg_iou']:>12.4f}" if h.get("fg_iou") is not None else f"{'-':>12}"
    print(f"{h['epoch']:>6}{h['miou']:>10.4f}{fg}")
fg = f", fg IoU {test['fg_iou']:.4f}, fg Dice {test['fg_dice']:.4f}" if test.get("fg_iou") is not None else ""
print(f"\nTest ({test['num_images']} images, best epoch {test['epoch']}): mIoU {test['miou']:.4f}{fg}, "
      f"pixel acc {test['pixel_acc']:.4f}")
print(f"{test['params'] / 1e6:.1f}M parameters, {test['ms_per_image']:.1f} ms per image")
print(f"Training {train_s // 60} min {train_s % 60} s, evaluation {eval_s // 60} min {eval_s % 60} s")
print(f"Peak GPU memory per epoch: see {os.path.join(exp_dir, 'log.txt')}")
print(f"Visualizations: {os.path.join(exp_dir, 'vis_test.png')}")
EOF
echo "Done. Results in $EXP_DIR"
