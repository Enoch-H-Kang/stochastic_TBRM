#!/usr/bin/env bash
set -euo pipefail

BENCHMARK="${1:?usage: $0 <scienceworld|alfworld> <tbrm|dmpo> [extra evaluator args...]}"
METHOD="${2:?usage: $0 <scienceworld|alfworld> <tbrm|dmpo> [extra evaluator args...]}"
shift 2

VISIBLE_GPUS="${CUDA_VISIBLE_DEVICES:-}"
if [[ "${VISIBLE_GPUS}" != "0" && "${VISIBLE_GPUS}" != "1" && "${VISIBLE_GPUS}" != "0,1" ]]; then
  echo "Set CUDA_VISIBLE_DEVICES explicitly to 0, 1, or 0,1; physical GPU 2 is forbidden." >&2
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${TBRM_EXPERIMENT_VENV:-${ROOT}/.venv-experiments}"
DMPO_ROOT="${DMPO_ROOT:-${ROOT}/benchmark_deps/DMPO}"
GENERATOR_MODEL="${GENERATOR_MODEL:-Qwen/Qwen3.5-4B}"
GENERATOR_API_BASE_URL="${GENERATOR_API_BASE_URL:-http://127.0.0.1:8000/v1}"
GENERATOR_API_KEY="${GENERATOR_API_KEY:-EMPTY}"
SPLIT="${SPLIT:-test}"
SEED="${SEED:-42}"
EPISODE_START="${EPISODE_START:-0}"

case "${BENCHMARK}:${SPLIT}" in
  scienceworld:test) DEFAULT_EPISODES=211 ;;
  scienceworld:dev) DEFAULT_EPISODES=194 ;;
  alfworld:test) DEFAULT_EPISODES=134 ;;
  alfworld:dev) DEFAULT_EPISODES=140 ;;
  scienceworld:train) DEFAULT_EPISODES=1483 ;;
  alfworld:train) DEFAULT_EPISODES=3321 ;;
  *) echo "Unknown benchmark/split: ${BENCHMARK}/${SPLIT}" >&2; exit 2 ;;
esac
EPISODES="${EPISODES:-${DEFAULT_EPISODES}}"

case "${BENCHMARK}" in
  scienceworld)
    CONFIG="${ROOT}/configs/agent_benchmarks/eval_scienceworld_phase.yaml"
    CHECKPOINT_DIR="${CHECKPOINT_DIR:-${ROOT}/runs/publishable/scienceworld_phase/final_checkpoint}"
    TRAJECTORY_BENCHMARK="scienceworld_phase"
    TBRM_FLAGS=(
      --critic-history-window-messages 2
      --scienceworld-augment-state
      --environment-valid-action-constraint
      --scienceworld-mask-unavailable-macros
      --scienceworld-candidate-limit-per-macro 128
    )
    BASELINE_FLAGS=(
      --critic-history-window-messages 2
      --environment-valid-action-constraint
    )
    ;;
  alfworld)
    CONFIG="${ROOT}/configs/agent_benchmarks/eval_alfworld_phase.yaml"
    CHECKPOINT_DIR="${CHECKPOINT_DIR:-${ROOT}/runs/publishable/alfworld_phase/final_checkpoint}"
    TRAJECTORY_BENCHMARK="alfworld_phase"
    TBRM_FLAGS=(
      --critic-history-window-messages 2
      --alfworld-augment-state
      --alfworld-command-executor
      --alfworld-mask-unavailable-macros
    )
    BASELINE_FLAGS=(
      --critic-history-window-messages 2
      --structured-observation-action-constraint
    )
    ;;
esac

OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/evals/publishable_phase/${METHOD}/${BENCHMARK}/${SPLIT}/seed_${SEED}}"
if [[ -e "${OUTPUT_DIR}/summary.json" || -e "${OUTPUT_DIR}/episodes.jsonl" ]]; then
  echo "Refusing to overwrite an existing evaluation bundle: ${OUTPUT_DIR}" >&2
  exit 2
fi

export PYTHONPATH="${ROOT}/src:${DMPO_ROOT}:${DMPO_ROOT}/envs/webshop/src:${PYTHONPATH:-}"
export ALFWORLD_DATA="${DMPO_ROOT}/eval_agent/data/alfworld"
export HF_HOME="${HF_HOME:-${ROOT}/.cache/huggingface}"
export TBRM_ATTENTION_BACKEND="${TBRM_ATTENTION_BACKEND:-math}"

if [[ "${METHOD}" == "tbrm" ]]; then
  exec "${VENV}/bin/python" -m tbrm_alignment.eval_dmpo_benchmark \
    --config "${CONFIG}" \
    --checkpoint-dir "${CHECKPOINT_DIR}" \
    --benchmark "${TRAJECTORY_BENCHMARK}" \
    --split "${SPLIT}" \
    --episodes "${EPISODES}" \
    --episode-start "${EPISODE_START}" \
    --seed "${SEED}" \
    --output-dir "${OUTPUT_DIR}" \
    --dmpo-root "${DMPO_ROOT}" \
    --generator-model "${GENERATOR_MODEL}" \
    --generator-api-base-url "${GENERATOR_API_BASE_URL}" \
    --generator-api-key "${GENERATOR_API_KEY}" \
    "${TBRM_FLAGS[@]}" \
    "$@"
elif [[ "${METHOD}" == "dmpo" ]]; then
  exec "${VENV}/bin/python" -m tbrm_alignment.eval_qwen_dmpo_baseline \
    --benchmark "${BENCHMARK}" \
    --trajectory-benchmark "${TRAJECTORY_BENCHMARK}" \
    --split "${SPLIT}" \
    --episodes "${EPISODES}" \
    --episode-start "${EPISODE_START}" \
    --seed "${SEED}" \
    --output-dir "${OUTPUT_DIR}" \
    --dmpo-root "${DMPO_ROOT}" \
    --generator-model "${GENERATOR_MODEL}" \
    --generator-api-base-url "${GENERATOR_API_BASE_URL}" \
    --generator-api-key "${GENERATOR_API_KEY}" \
    "${BASELINE_FLAGS[@]}" \
    "$@"
else
  echo "Unknown method: ${METHOD}; use tbrm or dmpo." >&2
  exit 2
fi
