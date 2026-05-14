#!/usr/bin/env bash
set -euo pipefail

MODEL="${GENERATOR_MODEL:-Qwen/Qwen3.5-4B}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
TP_SIZE="${TP_SIZE:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"

if ! command -v vllm >/dev/null 2>&1; then
  echo "vllm is not installed in this environment." >&2
  echo "Install a Qwen3.5-compatible vLLM build in a separate serving environment first." >&2
  exit 1
fi

exec vllm serve "${MODEL}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --reasoning-parser qwen3 \
  --language-model-only
