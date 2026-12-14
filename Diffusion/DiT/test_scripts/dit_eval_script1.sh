#!/usr/bin/env bash
# Evaluate the two finished DiT-B/4 Imagenette runs with the DiT paper's metrics
# (FID, sFID, Inception Score, Precision, Recall; see DiT/evaluate_metrics.py).
#
#   run A: results_imagenette_300_epoch_...   150 epochs, ~11K steps  -> raw "model" weights
#                                             (its EMA weights are still ~33% untrained, see fixed_errors.md)
#   run B: results_imagenette_1400_epoch_...  1400 epochs, ~102K steps -> "ema" weights (the paper's choice)
#          plus run B with "model" weights, to see how much the EMA helps.
#
# Needs the whole GPU: stop the DiT-B/2 training job first.
# Run inside tmux, then detach with Ctrl+b d:
#   bash ~/dit_eval_script1.sh > ~/dit_eval_1.log 2>&1 &
#   tail -f ~/dit_eval_1.log
#
# Steps for each configuration:
#   1. sample_ddp.py  (DiT env, GPU)  -> NUM_SAMPLES images with random class labels -> one .npz
#   2. evaluate_metrics.py eval --gpu (eval env, GPU) -> metrics .json
# Then a summary table of all configurations.
#
# Notes
#   * NUM_SAMPLES=10000 rather than the paper's 50,000: Imagenette's train set (the reference) has only
#     9,469 images. FID depends on the sample count and the reference set, so these numbers are only
#     comparable with each other (same reference, same count), NOT with the FIDs in the DiT paper.
#   * CFG_SCALE=1.5 is the guidance scale of the paper's headline FIDs (cfg 1.0 = no guidance,
#     used for its model-size comparison tables). Put several values in CFG_SCALES to compare.
#   * Disk: each configuration keeps a ~2 GB .npz (the PNG folder is deleted once the .npz exists).

set -euo pipefail

DIT_DIR=/home/exouser/Convolutional-Linear-Attention/Diffusion/DiT
DIT_PY=/home/exouser/dit-venv/bin
EVAL_PY=/home/exouser/dit-eval-venv/bin/python

NUM_SAMPLES=10000
CFG_SCALES="1.5"
SAMPLING_STEPS=250
PER_GPU_BATCH=64
SEED=0
REF_NPZ=$DIT_DIR/eval/ref_imagenette_train_256.npz
OUT_DIR=$DIT_DIR/eval/dit_eval_1

# name | model | checkpoint | weights
CONFIGS=(
  "B4_150ep_model|DiT-B/4|$DIT_DIR/results_imagenette_300_epoch_256_size_128_batch_size/000-DiT-B-4/checkpoints/final_save.pt|model"
  "B4_1400ep_ema|DiT-B/4|$DIT_DIR/results_imagenette_1400_epoch_256_size_128_batch_size/000-DiT-B-4/checkpoints/final_save.pt|ema"
  "B4_1400ep_model|DiT-B/4|$DIT_DIR/results_imagenette_1400_epoch_256_size_128_batch_size/000-DiT-B-4/checkpoints/final_save.pt|model"
)

cd "$DIT_DIR"
mkdir -p "$OUT_DIR"

# Reference batch of real Imagenette train images (built once, reused).
if [ ! -f "$REF_NPZ" ]; then
  "$EVAL_PY" evaluate_metrics.py make-ref --image-dir /home/exouser/imagenette2/train --out "$REF_NPZ"
fi

for CFG in $CFG_SCALES; do
  for ENTRY in "${CONFIGS[@]}"; do
    IFS='|' read -r NAME MODEL CKPT WEIGHTS <<< "$ENTRY"
    RUN_DIR=$OUT_DIR/${NAME}_cfg${CFG}
    RESULT_JSON=$RUN_DIR/metrics.json
    if [ -f "$RESULT_JSON" ]; then
      echo "=== $NAME cfg $CFG: already done, skipping"
      continue
    fi
    echo "=== $NAME cfg $CFG: sampling $NUM_SAMPLES images ($MODEL, $WEIGHTS weights)"
    mkdir -p "$RUN_DIR"

    # sample_ddp.py writes PNGs to <sample-dir>/<auto name>/ and then <sample-dir>/<auto name>.npz
    "$DIT_PY/torchrun" --nnodes=1 --nproc_per_node=1 --standalone sample_ddp.py \
      --model "$MODEL" \
      --ckpt "$CKPT" \
      --weights "$WEIGHTS" \
      --image-size 256 \
      --num-classes 10 \
      --vae ema \
      --cfg-scale "$CFG" \
      --num-sampling-steps "$SAMPLING_STEPS" \
      --num-fid-samples "$NUM_SAMPLES" \
      --per-proc-batch-size "$PER_GPU_BATCH" \
      --global-seed "$SEED" \
      --sample-dir "$RUN_DIR"

    SAMPLE_NPZ=$(ls "$RUN_DIR"/*.npz | head -n 1)
    rm -rf "${SAMPLE_NPZ%.npz}"   # PNG folder: same images as the .npz

    echo "=== $NAME cfg $CFG: computing metrics"
    "$EVAL_PY" evaluate_metrics.py eval "$REF_NPZ" "$SAMPLE_NPZ" --gpu --out "$RESULT_JSON"
  done
done

# ---------------------------------------------------------------- summary table
"$EVAL_PY" - "$OUT_DIR" <<'EOF'
import json, sys, glob, os
rows = []
for path in sorted(glob.glob(os.path.join(sys.argv[1], "*", "metrics.json"))):
    r = json.load(open(path))
    rows.append((os.path.basename(os.path.dirname(path)), r))
print()
print(f"{'configuration':<28}{'FID':>8}{'sFID':>8}{'IS':>8}{'Prec':>8}{'Recall':>8}")
for name, r in rows:
    print(f"{name:<28}{r['fid']:>8.2f}{r['sfid']:>8.2f}{r['inception_score']:>8.2f}"
          f"{r['precision']:>8.3f}{r['recall']:>8.3f}")
print("\nFID/sFID: lower is better. IS/Precision/Recall: higher is better.")
EOF
echo "Done. Results in $OUT_DIR"

# bash ~/dit_eval_script1.sh > ~/dit_eval_1.log 2>&1 &
# tail -f ~/dit_eval_1.log