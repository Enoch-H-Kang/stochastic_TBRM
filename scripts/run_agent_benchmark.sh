#!/usr/bin/env bash
set -euo pipefail

BENCHMARK="${1:?usage: $0 <scienceworld|alfworld> [tbrm|dmpo] [extra evaluator args...]}"
METHOD="${2:-tbrm}"
VISIBLE_GPUS="${CUDA_VISIBLE_DEVICES:-}"
if [[ "${VISIBLE_GPUS}" != "0" && "${VISIBLE_GPUS}" != "1" && "${VISIBLE_GPUS}" != "0,1" ]]; then
  echo "Set CUDA_VISIBLE_DEVICES explicitly to 0, 1, or 0,1; physical GPU 2 is forbidden." >&2
  exit 2
fi
if [[ $# -ge 2 ]]; then shift 2; else shift 1; fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${TBRM_EXPERIMENT_VENV:-${ROOT}/.venv-experiments}"
DMPO_ROOT="${DMPO_ROOT:-${ROOT}/benchmark_deps/DMPO}"
ARTIFACT_ROOT="${TBRM_BENCHMARK_ARTIFACTS:-${ROOT}/artifacts/stochastic-tbrm-agent-benchmarks}"
GENERATOR_MODEL="${GENERATOR_MODEL:-Qwen/Qwen3.5-4B}"
GENERATOR_API_BASE_URL="${GENERATOR_API_BASE_URL:-http://127.0.0.1:8000/v1}"
GENERATOR_API_KEY="${GENERATOR_API_KEY:-EMPTY}"

case "${BENCHMARK}" in
  scienceworld)
    CONFIG="${ROOT}/configs/agent_benchmarks/scienceworld.yaml"
    TBRM_CHECKPOINT="${ARTIFACT_ROOT}/tbrm/scienceworld"
    SPLIT="${SPLIT:-test}"
    EPISODES="${EPISODES:-211}"
    TBRM_BENCHMARK="scienceworld"
    TBRM_FLAGS=()
    TBRM_FLAGS+=(
      --critic-history-window-messages 2
      --environment-valid-action-constraint
    )
    DMPO_FLAGS=(--environment-valid-action-constraint)
    ;;
  alfworld)
    CONFIG="${ROOT}/configs/agent_benchmarks/alfworld.yaml"
    TBRM_CHECKPOINT="${ARTIFACT_ROOT}/tbrm/alfworld"
    SPLIT="${SPLIT:-test}"
    EPISODES="${EPISODES:-134}"
    TBRM_BENCHMARK="alfworld_refined"
    TBRM_FLAGS=(
      --critic-history-window-messages 2
      --alfworld-augment-state
      --alfworld-command-executor
      --alfworld-mask-unavailable-macros
    )
    DMPO_FLAGS=()
    ;;
  *)
    echo "Unknown benchmark: ${BENCHMARK}" >&2
    exit 2
    ;;
esac

export PYTHONPATH="${ROOT}/src:${DMPO_ROOT}:${DMPO_ROOT}/envs/webshop/src:${PYTHONPATH:-}"
export ALFWORLD_DATA="${DMPO_ROOT}/eval_agent/data/alfworld"
export HF_HOME="${HF_HOME:-${ROOT}/.cache/huggingface}"
export TBRM_ATTENTION_BACKEND="${TBRM_ATTENTION_BACKEND:-math}"

if [[ "${METHOD}" == "tbrm" ]]; then
  OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/evals/agent_benchmarks/tbrm/${BENCHMARK}/${SPLIT}}"
  exec "${VENV}/bin/python" -m tbrm_alignment.eval_dmpo_benchmark \
    --config "${CONFIG}" \
    --checkpoint-dir "${TBRM_CHECKPOINT}" \
    --benchmark "${TBRM_BENCHMARK}" \
    --split "${SPLIT}" \
    --episodes "${EPISODES}" \
    --output-dir "${OUTPUT_DIR}" \
    --dmpo-root "${DMPO_ROOT}" \
    --generator-model "${GENERATOR_MODEL}" \
    --generator-api-base-url "${GENERATOR_API_BASE_URL}" \
    --generator-api-key "${GENERATOR_API_KEY}" \
    "${TBRM_FLAGS[@]}" \
    "$@"
elif [[ "${METHOD}" == "dmpo" ]]; then
  OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/evals/agent_benchmarks/dmpo-qwen35/${BENCHMARK}/${SPLIT}}"
  exec "${VENV}/bin/python" -m tbrm_alignment.eval_qwen_dmpo_baseline \
    --benchmark "${BENCHMARK}" \
    --split "${SPLIT}" \
    --episodes "${EPISODES}" \
    --output-dir "${OUTPUT_DIR}" \
    --dmpo-root "${DMPO_ROOT}" \
    --generator-model "${GENERATOR_MODEL}" \
    --generator-api-base-url "${GENERATOR_API_BASE_URL}" \
    --generator-api-key "${GENERATOR_API_KEY}" \
    "${DMPO_FLAGS[@]}" \
    "$@"
else
  echo "Unknown method: ${METHOD}; use tbrm or dmpo." >&2
  exit 2
fi
