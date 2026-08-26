#!/usr/bin/env bash
set -euo pipefail

BENCHMARK="${1:?usage: $0 <scienceworld|alfworld> [base|dmpo]}"
METHOD="${2:-base}"
VISIBLE_GPUS="${CUDA_VISIBLE_DEVICES:-}"
if [[ "${VISIBLE_GPUS}" != "0" && "${VISIBLE_GPUS}" != "1" && "${VISIBLE_GPUS}" != "0,1" ]]; then
  echo "Set CUDA_VISIBLE_DEVICES explicitly to 0, 1, or 0,1; physical GPU 2 is forbidden." >&2
  exit 2
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${TBRM_EXPERIMENT_VENV:-${ROOT}/.venv-experiments}"
ARTIFACT_ROOT="${TBRM_BENCHMARK_ARTIFACTS:-${ROOT}/artifacts/stochastic-tbrm-agent-benchmarks}"

case "${BENCHMARK}" in scienceworld|alfworld) ;; *) echo "Unknown benchmark: ${BENCHMARK}" >&2; exit 2;; esac
ARGS=(
  --model "${GENERATOR_MODEL:-Qwen/Qwen3.5-4B}"
  --revision "${GENERATOR_MODEL_REVISION:-851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a}"
  --host "${HOST:-127.0.0.1}"
  --port "${PORT:-8000}"
  --max-batch-size "${GENERATOR_MAX_BATCH_SIZE:-1}"
  --batch-wait-ms "${GENERATOR_BATCH_WAIT_MS:-0}"
)
if [[ "${METHOD}" == "dmpo" ]]; then
  ARGS+=(--adapter "${ARTIFACT_ROOT}/dmpo-qwen35/${BENCHMARK}")
elif [[ "${METHOD}" != "base" ]]; then
  echo "Unknown generator method: ${METHOD}; use base or dmpo." >&2
  exit 2
fi

export HF_HOME="${HF_HOME:-${ROOT}/.cache/huggingface}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
exec "${VENV}/bin/python" "${ROOT}/scripts/serve_qwen35_transformers_openai.py" "${ARGS[@]}"
