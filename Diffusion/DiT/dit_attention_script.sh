#!/usr/bin/env bash
# Train DiT / FCDiT with different attention layers on Imagenette2, then evaluate every run with the
# DiT paper's metrics (FID, sFID, Inception Score, Precision, Recall), the same way as dit_eval_script1.sh.
#
#   DiT   = original token DiT (models.py); attention: mha (softmax, original), mhla, cla, kvt, convnn,
#           convnn-sampled, convnn-fast (options: model_config.py)
#   FCDiT = fully convolutional DiT, no flattening, no nn.Linear (models_fcdit.py); attention: cla, mha (conv softmax)
#
# Run inside tmux, then detach with Ctrl+b d:
#   bash dit_attention_script.sh > ~/dit_attention.log 2>&1 &
#   tail -f ~/dit_attention.log
#
# Steps for each configuration in CONFIGS:
#   1. train.py      (DiT env, GPU) -> results_attention/<name>/000-<model>/checkpoints/final_save.pt
#                    skipped if that run already finished
#   2. sample.py     -> a 5x2 grid of one image per class (quick visual check)
#   3. sample_ddp.py -> NUM_SAMPLES images -> one .npz      (attention settings are read from the checkpoint)
#   4. evaluate_metrics.py eval --gpu (eval env) -> metrics.json, skipped if it exists
# Then a summary table of every configuration.
#
# Notes
#   * Same evaluation settings as dit_eval_script1.sh (10K samples, cfg 1.5, 250 steps, Imagenette train as
#     reference), so these FIDs are comparable with each other and with that script's runs, not with the paper.
#   * Budget: DiT-B/4 at batch 128 is ~1.4 steps/s on an A100 40GB -> 1400 epochs (~102K steps) is ~20 h per
#     configuration, plus ~1-2 h of sampling/evaluation each. Lower EPOCHS for a quicker comparison, and use
#     WEIGHTS="model" below ~50K steps (the EMA has not caught up yet; see fixed_errors.md).
#   * Disk: each checkpoint is ~2 GB (DiT-B); each evaluated configuration keeps a ~2 GB .npz.
#   * Needs the whole GPU: stop other training jobs first.

set -euo pipefail

REPO=${REPO:-/home/exouser/Convolutional-Linear-Attention}   # this repository (Module/ is imported from here)
DIT_DIR=$REPO/Diffusion/DiT
DIT_PY=/home/exouser/dit-venv/bin
EVAL_PY=/home/exouser/dit-eval-venv/bin/python
DATA=/home/exouser/imagenette2/train

EPOCHS=1400
BATCH=128
IMAGE_SIZE=256          # train.py only accepts 256 or 512
CKPT_EVERY=50000
RESULTS_ROOT=$DIT_DIR/results_attention

NUM_SAMPLES=10000
CFG_SCALES="1.5"
WEIGHTS="ema"           # "ema", "model" or "ema model"
SAMPLING_STEPS=250
PER_GPU_BATCH=64
SEED=0
REF_NPZ=${REF_NPZ:-/home/exouser/DiT/eval/ref_imagenette_train_256.npz}   # reused from dit_eval_script1.sh
OUT_DIR=$DIT_DIR/eval/dit_attention

# name | model | attention flags (see model_config.py)
CONFIGS=(
  "B4_mha|DiT-B/4|--attention mha"
  "B4_mhla|DiT-B/4|--attention mhla"
  "FCB4_cla|FCDiT-B/4|--attention cla"
  "FCB4_cla_blk_loc|FCDiT-B/4|--attention cla --attn-num-blocks 2 --attn-local-kernel 3"   # 8x8 grid -> 2x2 blocks
  "FCB4_mha|FCDiT-B/4|--attention mha"
  # Top-k attentions. DiT-B/4 has 8x8 = 64 tokens, so topk / K / samples are chosen below 64
  # (kvt with topk >= 64 is plain softmax attention).
  "B4_kvt|DiT-B/4|--attention kvt --attn-topk 16"
  "B4_convnn|DiT-B/4|--attention convnn --attn-convnn-k 9"
  "B4_convnn_sampled|DiT-B/4|--attention convnn-sampled --attn-convnn-k 9 --attn-num-samples 32"
  # Same function as B4_convnn with fused Triton kernels (needs triton; check Module/test_attention.py on the GPU first):
  # "B4_convnn_fast|DiT-B/4|--attention convnn-fast --attn-convnn-k 9"
  # Token DiT + CLA computes the same function as B4_mhla (1x1 conv == nn.Linear); only useful with CLA options:
  # "B4_cla_blk_loc|DiT-B/4|--attention cla --attn-num-blocks 2 --attn-local-kernel 3"
  # Feature-map ablation:
  # "FCB4_cla_relu|FCDiT-B/4|--attention cla --attn-feature-map relu"
)

# Without this, B/2 models at batch 128 can hit fragmentation OOMs in the VAE encoder (fixed_errors.md #7).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$DIT_DIR"
mkdir -p "$OUT_DIR" "$RESULTS_ROOT"

latest_final_ckpt() {  # newest finished run of a configuration, or nothing
  ls -d "$RESULTS_ROOT/$1"/*/checkpoints/final_save.pt 2>/dev/null | sort | tail -n 1
}

# ---------------------------------------------------------------- training
for ENTRY in "${CONFIGS[@]}"; do
  IFS='|' read -r NAME MODEL ATTN <<< "$ENTRY"
  read -r -a ATTN_ARGS <<< "$ATTN"
  if [ -n "$(latest_final_ckpt "$NAME")" ]; then
    echo "=== $NAME: already trained, skipping"
    continue
  fi
  echo "=== $NAME: training $MODEL $ATTN for $EPOCHS epochs"
  "$DIT_PY/torchrun" --nnodes=1 --nproc_per_node=1 --standalone train.py \
    --data-path "$DATA" \
    --results-dir "$RESULTS_ROOT/$NAME" \
    --model "$MODEL" \
    "${ATTN_ARGS[@]}" \
    --image-size "$IMAGE_SIZE" \
    --num-classes 10 \
    --epochs "$EPOCHS" \
    --global-batch-size "$BATCH" \
    --vae ema \
    --num-workers 4 \
    --log-every 100 \
    --ckpt-every "$CKPT_EVERY"
done

# ---------------------------------------------------------------- sampling + metrics
if [ ! -f "$REF_NPZ" ]; then
  mkdir -p "$(dirname "$REF_NPZ")"
  "$EVAL_PY" evaluate_metrics.py make-ref --image-dir "$DATA" --out "$REF_NPZ"
fi

for ENTRY in "${CONFIGS[@]}"; do
  IFS='|' read -r NAME MODEL ATTN <<< "$ENTRY"
  CKPT=$(latest_final_ckpt "$NAME")
  if [ -z "$CKPT" ]; then
    echo "=== $NAME: no final checkpoint, skipping evaluation"
    continue
  fi
  EXP_DIR=$(dirname "$(dirname "$CKPT")")

  for W in $WEIGHTS; do
    # Quick visual check: one image per class.
    if [ ! -f "$EXP_DIR/images/final_$W/sample.png" ]; then
      "$DIT_PY/python" sample.py --model "$MODEL" --ckpt "$CKPT" --weights "$W" \
        --vae ema --image-size "$IMAGE_SIZE" --num-classes 10 --cfg-scale 4.0 \
        --num-sampling-steps "$SAMPLING_STEPS" --seed "$SEED" --save_dir "$EXP_DIR/images/final_$W"
    fi

    for CFG in $CFG_SCALES; do
      RUN_DIR=$OUT_DIR/${NAME}_${W}_cfg${CFG}
      RESULT_JSON=$RUN_DIR/metrics.json
      if [ -f "$RESULT_JSON" ]; then
        echo "=== $NAME $W cfg $CFG: already evaluated, skipping"
        continue
      fi
      echo "=== $NAME $W cfg $CFG: sampling $NUM_SAMPLES images"
      mkdir -p "$RUN_DIR"
      "$DIT_PY/torchrun" --nnodes=1 --nproc_per_node=1 --standalone sample_ddp.py \
        --model "$MODEL" \
        --ckpt "$CKPT" \
        --weights "$W" \
        --image-size "$IMAGE_SIZE" \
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

      echo "=== $NAME $W cfg $CFG: computing metrics"
      "$EVAL_PY" evaluate_metrics.py eval "$REF_NPZ" "$SAMPLE_NPZ" --gpu --out "$RESULT_JSON"
    done
  done
done

# ---------------------------------------------------------------- summary table
"$EVAL_PY" - "$OUT_DIR" <<'EOF'
import json, sys, glob, os
print()
print(f"{'configuration':<32}{'FID':>8}{'sFID':>8}{'IS':>8}{'Prec':>8}{'Recall':>8}")
for path in sorted(glob.glob(os.path.join(sys.argv[1], "*", "metrics.json"))):
    r = json.load(open(path))
    name = os.path.basename(os.path.dirname(path))
    print(f"{name:<32}{r['fid']:>8.2f}{r['sfid']:>8.2f}{r['inception_score']:>8.2f}"
          f"{r['precision']:>8.3f}{r['recall']:>8.3f}")
print("\nFID/sFID: lower is better. IS/Precision/Recall: higher is better.")
EOF
echo "Done. Results in $OUT_DIR"
