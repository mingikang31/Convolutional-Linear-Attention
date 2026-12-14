#!/usr/bin/env bash
# Train and evaluate segmentation models with interchangeable attention on CUB-200-2011 and Oxford-IIIT Pet
# (add "voc" to DATASETS for Pascal VOC 2012), then print one summary table.
#
# Run inside tmux, then detach with Ctrl+b d:
#   bash seg_script_1.sh > ~/seg_run_1.log 2>&1 &
#   tail -f ~/seg_run_1.log
#
# Steps for each dataset x configuration:
#   1. train.py    -> results/<dataset>/<name>/000-.../{best.pt, last.pt, log.txt, history.json}
#                     best.pt = best mIoU on a held-out 10% of the training split; skipped if already trained
#   2. evaluate.py -> eval/<dataset>_<name>/metrics.json (+ vis_test.png): best.pt on the official test split
#                     (VOC: val), at each image's original resolution; skipped if it exists
# Then the summary table (mIoU, foreground IoU, pixel accuracy, parameters, ms per image).
#
# Notes
#   * --download fetches CUB (CaltechDATA), Pets and VOC (torchvision) into DATA_ROOT on first use.
#     The VOC host is sometimes down; then download VOCtrainval_11-May-2012.tar by hand into DATA_ROOT.
#   * fcn8s / segnet / pspnet / deeplabv3plus start from ImageNet backbones (downloaded by torchvision);
#     unet and segformer train from scratch. Compare attention types within one architecture.
#   * kvt / convnn / convnn-sampled / convnn-fast (Module/ConvNN.py, KvtAttention.py, FastConvNN.py) work on
#     flattened tokens and build the full N x N score matrix, like softmax attention.
#   * SegFormer "mha" is SegFormer's own efficient attention (K/V reduced by the stage's sr ratio, which also
#     adds parameters); mhla and cla attend over every position.
#   * Budget at 256 px, batch 16, 100 epochs: roughly 30-90 min per configuration on an A100 for CUB
#     (5.4K training images), less for Pets (3.3K). Softmax attention at full resolution (unet --attn-levels 5)
#     is much slower than linear attention.

set -euo pipefail

REPO=${REPO:-/home/exouser/Convolutional-Linear-Attention}
SEG_DIR=$REPO/Segmentation
PY=/home/exouser/dit-venv/bin/python
DATA_ROOT=/home/exouser/seg_data

DATASETS="cub pets"
EPOCHS=100
BATCH=16
IMAGE_SIZE=256
LR=3e-4
RESULTS_ROOT=$SEG_DIR/results
OUT_DIR=$SEG_DIR/eval

# name | model | flags (see train.py --help)
CONFIGS=(
  # classic CNNs
  "unet|unet|--attention none"
  "fcn8s|fcn8s|--attention none"
  "segnet|segnet|--attention none"
  "pspnet|pspnet|--attention none"
  "deeplabv3plus|deeplabv3plus|--attention none"
  # U-Net with attention at the bottleneck (1/16): softmax vs. linear vs. convolutional linear
  "unet_mha|unet|--attention mha"
  "unet_mhla|unet|--attention mhla"
  "unet_cla|unet|--attention cla"
  "unet_kvt|unet|--attention kvt --attn-topk 64"
  "unet_convnn|unet|--attention convnn --attn-convnn-k 9"
  "unet_convnn_sampled|unet|--attention convnn-sampled --attn-convnn-k 9 --attn-num-samples 64"
  # U-Net with attention down to 1/4 resolution (4,096 positions at 256 px), where linear attention pays off
  "unet_mha_lv3|unet|--attention mha --attn-levels 3"
  "unet_cla_lv3|unet|--attention cla --attn-levels 3"
  # DeepLabV3+ with attention after ASPP
  "deeplabv3plus_cla|deeplabv3plus|--attention cla"
  # SegFormer-B1: the attention is the whole encoder; with cla it is a fully convolutional transformer
  "segformer_b1_mha|segformer-b1|--attention mha"
  "segformer_b1_mhla|segformer-b1|--attention mhla"
  "segformer_b1_cla|segformer-b1|--attention cla"
  "segformer_b1_cla_blk_loc|segformer-b1|--attention cla --attn-num-blocks 2 --attn-local-kernel 3"
  # kvt / convnn build N x N scores at every stage (4,096 tokens in stage 1 at 256 px): heavy on memory.
  # "segformer_b1_kvt|segformer-b1|--attention kvt --attn-topk 64"
  # "segformer_b1_convnn|segformer-b1|--attention convnn --attn-convnn-k 9"
)

cd "$SEG_DIR"
mkdir -p "$OUT_DIR"

latest_best_ckpt() {  # newest finished run of a configuration, or nothing
  ls -d "$RESULTS_ROOT/$1/$2"/*/last.pt 2>/dev/null | sort | tail -n 1 | sed 's|last.pt$|best.pt|'
}

for DATASET in $DATASETS; do
  for ENTRY in "${CONFIGS[@]}"; do
    IFS='|' read -r NAME MODEL FLAGS <<< "$ENTRY"
    read -r -a EXTRA <<< "$FLAGS"

    if [ -z "$(latest_best_ckpt "$DATASET" "$NAME")" ]; then
      echo "=== $DATASET $NAME: training $MODEL $FLAGS"
      "$PY" train.py \
        --dataset "$DATASET" \
        --data-root "$DATA_ROOT" \
        --download \
        --model "$MODEL" \
        "${EXTRA[@]}" \
        --image-size "$IMAGE_SIZE" \
        --epochs "$EPOCHS" \
        --batch-size "$BATCH" \
        --lr "$LR" \
        --results-dir "$RESULTS_ROOT/$DATASET/$NAME"
    else
      echo "=== $DATASET $NAME: already trained, skipping"
    fi

    RESULT_JSON=$OUT_DIR/${DATASET}_${NAME}/metrics.json
    if [ -f "$RESULT_JSON" ]; then
      echo "=== $DATASET $NAME: already evaluated, skipping"
      continue
    fi
    echo "=== $DATASET $NAME: evaluating on the test split"
    "$PY" evaluate.py --ckpt "$(latest_best_ckpt "$DATASET" "$NAME")" --out "$RESULT_JSON" --save-vis 16
  done
done

# ---------------------------------------------------------------- summary table
"$PY" - "$OUT_DIR" <<'EOF'
import json, sys, glob, os
rows = [json.load(open(p)) | {"name": os.path.basename(os.path.dirname(p))}
        for p in sorted(glob.glob(os.path.join(sys.argv[1], "*", "metrics.json")))]
print()
print(f"{'configuration':<36}{'mIoU':>8}{'fg IoU':>8}{'pix acc':>9}{'val mIoU':>10}{'params':>9}{'ms/img':>8}")
for r in rows:
    fg = f"{r['fg_iou']:>8.4f}" if r.get("fg_iou") is not None else f"{'-':>8}"
    val = f"{r['val_miou']:>10.4f}" if r.get("val_miou") is not None else f"{'-':>10}"
    print(f"{r['name']:<36}{r['miou']:>8.4f}{fg}{r['pixel_acc']:>9.4f}{val}{r['params'] / 1e6:>8.1f}M{r['ms_per_image']:>8.1f}")
print("\nTest split at original resolution (VOC: val). fg IoU = foreground class IoU (2-class datasets).")
EOF
echo "Done. Metrics in $OUT_DIR"
