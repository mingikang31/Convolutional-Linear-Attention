#!/usr/bin/env bash
# Attention speed benchmarks on a GPU node: the GPU (e.g. A100) and the node's CPUs (Module/benchmark.py).
#
#   bash ~/Convolutional-Linear-Attention/Module/run_benchmarks.sh 2>&1 | tee ~/attention_benchmark.log
#
# Runs, each saved as JSON + a Markdown table in $OUT (combined in $OUT/all.md):
#   gpu_fp32            forward+backward, fp32 (TF32 off: true fp32)
#   gpu_tf32            forward+backward, fp32 with TF32 matmuls and convolutions (the A100's fast fp32 path)
#   gpu_bf16            forward+backward, bf16 autocast (how the segmentation models train)
#   gpu_bf16_inference  forward only, bf16 autocast
#   gpu_bf16_batch16    forward+backward, bf16, batch 16 (closer to a training batch)
#   cpu_fp32            forward+backward on the CPU, all cores
#   cpu_fp32_inference  forward only on the CPU, all cores
#   gpu_bf16_dims       1D / 2D / 3D at equal token counts N, every attention + every CLA option, bf16
#   gpu_fp32_dims       the same in fp32 (TF32 off)
#   cpu_fp32_dims       the same on the CPU (smaller N)
# The *_dims passes split N = 2^k over the dims, e.g. N = 4096 -> (4096,), (64, 64), (16, 16, 16). Token layers
# are timed including their flatten to a (B, N, C) sequence and back; CLA and ConvMHA never flatten.
# Each cell: median of 3 runs of 10 steps (min-max), the same format as the MPS table in the README.
#
# Use an idle GPU and node: a training job on the same GPU or CPUs changes every number. The script stops if
# the GPU already runs a process (ALLOW_BUSY_GPU=1 to run anyway). Expect roughly 1-2 hours in total (not yet
# measured on an A100); softmax, KVT and ConvNN build N x N scores, so at large N they may run out of memory or
# pass --max-ms: reported as OOM / skip, and the larger sizes of that layer are skipped.
# Run only some passes with PASSES, e.g. PASSES="gpu_bf16_dims cpu_fp32_dims" bash run_benchmarks.sh
#
# Settings can be overridden from the environment, e.g. GPU_SIZES="16 32 64" CPU_THREADS=16 bash run_benchmarks.sh

set -uo pipefail

REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
PY=${PY:-$HOME/dit-venv/bin/python}             # any Python with torch (and timm-free: Module needs only torch)
[ -x "$PY" ] || PY=$(command -v python3)
OUT=${OUT:-$REPO/Module/benchmark_results/$(hostname)_$(date +%Y%m%d_%H%M)}
DIM=${DIM:-256}
HEADS=${HEADS:-8}
BATCH=${BATCH:-4}                               # batch 4 matches the MPS table in the README
REPEATS=${REPEATS:-3}
ITERS=${ITERS:-10}
GPU_SIZES=${GPU_SIZES:-"16 32 64 96 128"}
CPU_SIZES=${CPU_SIZES:-"16 32 64"}
CPU_ITERS=${CPU_ITERS:-5}
CPU_THREADS=${CPU_THREADS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}
GPU_TOKENS=${GPU_TOKENS:-"256 1024 4096 16384 65536"}   # *_dims passes
CPU_TOKENS=${CPU_TOKENS:-"256 1024 4096"}
ALL_PASSES="gpu_fp32 gpu_tf32 gpu_bf16 gpu_bf16_inference gpu_bf16_batch16 cpu_fp32 cpu_fp32_inference
            gpu_bf16_dims gpu_fp32_dims cpu_fp32_dims"
PASSES=${PASSES:-$ALL_PASSES}
# Only layers whose name contains one of these |-separated strings (case-insensitive), e.g.
#   LAYERS="FLICK|CLA dynamic|tokens (SDPA)|CLA conv backend" bash run_benchmarks.sh
LAYERS=${LAYERS:-}
LAYER_ARGS=()
if [ -n "$LAYERS" ]; then
  IFS='|' read -ra LAYER_LIST <<< "$LAYERS"
  LAYER_ARGS=(--layers "${LAYER_LIST[@]}")
fi

cd "$REPO"
mkdir -p "$OUT"

echo "=== $(hostname), $(date)"
echo "=== python $PY, results in $OUT"
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,driver_version --format=csv,noheader || true
BUSY=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
if [ "${BUSY:-0}" -gt 0 ] && [ "${ALLOW_BUSY_GPU:-0}" != 1 ]; then
  echo "The GPU is running $BUSY other process(es): the timings would be wrong. Use an idle GPU" >&2
  echo "(CUDA_VISIBLE_DEVICES=<idle gpu>), or set ALLOW_BUSY_GPU=1 to run anyway." >&2
  exit 1
fi
lscpu 2>/dev/null | grep -E "Model name|^CPU\(s\)|Thread|Socket" || true

FAILED=()
run() {  # run NAME ARGS...: one benchmark.py call, its output also in NAME.log (only if NAME is in PASSES)
  local name=$1
  shift
  [[ " $(echo $PASSES) " == *" $name "* ]] || return 0
  echo
  echo "=== $name: $* ($(date +%H:%M:%S))"
  if ! "$PY" -m Module.benchmark --dim "$DIM" --heads "$HEADS" --repeats "$REPEATS" --out "$OUT/$name.json" "$@" \
      ${LAYER_ARGS[@]+"${LAYER_ARGS[@]}"} 2>&1 | tee "$OUT/$name.log"; then
    FAILED+=("$name")
  fi
}

# shellcheck disable=SC2086  # the size lists are meant to split into words
{
run gpu_fp32           --device cuda --batch "$BATCH" --iters "$ITERS" --sizes $GPU_SIZES --no-tf32
run gpu_tf32           --device cuda --batch "$BATCH" --iters "$ITERS" --sizes $GPU_SIZES --tf32
run gpu_bf16           --device cuda --batch "$BATCH" --iters "$ITERS" --sizes $GPU_SIZES --amp bf16
run gpu_bf16_inference --device cuda --batch "$BATCH" --iters "$ITERS" --sizes $GPU_SIZES --amp bf16 --forward-only
run gpu_bf16_batch16   --device cuda --batch 16       --iters "$ITERS" --sizes $GPU_SIZES --amp bf16
run cpu_fp32           --device cpu  --batch "$BATCH" --iters "$CPU_ITERS" --sizes $CPU_SIZES --threads "$CPU_THREADS"
run cpu_fp32_inference --device cpu  --batch "$BATCH" --iters "$CPU_ITERS" --sizes $CPU_SIZES --threads "$CPU_THREADS" \
    --forward-only
run gpu_bf16_dims      --device cuda --batch "$BATCH" --iters "$ITERS" --dims 1 2 3 --tokens $GPU_TOKENS --suite all \
    --amp bf16
run gpu_fp32_dims      --device cuda --batch "$BATCH" --iters "$ITERS" --dims 1 2 3 --tokens $GPU_TOKENS --suite all \
    --no-tf32
run cpu_fp32_dims      --device cpu  --batch "$BATCH" --iters "$CPU_ITERS" --dims 1 2 3 --tokens $CPU_TOKENS --suite all \
    --threads "$CPU_THREADS"
}

for name in $ALL_PASSES; do
  [ -f "$OUT/$name.md" ] && { echo "### $name"; echo; cat "$OUT/$name.md"; echo; }
done > "$OUT/all.md"

echo
echo "=== Done $(date). Tables: $OUT/all.md (JSON per run next to it)"
[ ${#FAILED[@]} -gt 0 ] && echo "Failed runs: ${FAILED[*]} (see their .log files)"
exit 0
