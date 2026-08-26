#!/usr/bin/env bash
set -euo pipefail

BENCHMARK="${1:?usage: $0 <scienceworld|alfworld> <output-root>}"
OUTPUT_ROOT="${2:?usage: $0 <scienceworld|alfworld> <output-root>}"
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
SEED="${SEED:-42}"
PART_NUM="${PART_NUM:-1}"
PART_IDX="${PART_IDX:--1}"
CRITIC_HISTORY_WINDOW_MESSAGES="${CRITIC_HISTORY_WINDOW_MESSAGES:-2}"
GENERATOR_HISTORY_WINDOW_MESSAGES="${GENERATOR_HISTORY_WINDOW_MESSAGES:-6}"
ENVIRONMENT_COMMAND_LIMIT="${ENVIRONMENT_COMMAND_LIMIT:-32}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-96}"

case "${BENCHMARK}" in
  scienceworld)
    TOTAL_EPISODES=1483
    TRAJECTORY_BENCHMARK="${TRAJECTORY_BENCHMARK:-scienceworld_phase}"
    BENCHMARK_FLAGS=(
      --environment-valid-action-constraint
      --task-id-file "${ROOT}/data/dmpo/scienceworld_phase_expert_train_only.jsonl"
    )
    ;;
  alfworld)
    TOTAL_EPISODES=3321
    TRAJECTORY_BENCHMARK="${TRAJECTORY_BENCHMARK:-alfworld_phase}"
    BENCHMARK_FLAGS=(--structured-observation-action-constraint)
    ;;
  *)
    echo "Unknown benchmark: ${BENCHMARK}" >&2
    exit 2
    ;;
esac

if (( PART_NUM > 1 )); then
  if (( PART_IDX < 0 || PART_IDX >= PART_NUM )); then
    echo "PART_IDX must be in [0, PART_NUM) when sharding." >&2
    exit 2
  fi
  BUNDLE_NAME="seed_${SEED}_part_${PART_IDX}_of_${PART_NUM}"
  if [[ "${BENCHMARK}" == "scienceworld" ]]; then
    # SciWorldTask.load_tasks uses fixed-width contiguous slices of this size.
    PART_LENGTH=$(( TOTAL_EPISODES / PART_NUM + 1 ))
    PART_START=$(( PART_LENGTH * PART_IDX ))
    PART_END=$(( PART_LENGTH * (PART_IDX + 1) ))
    (( PART_END > TOTAL_EPISODES )) && PART_END=${TOTAL_EPISODES}
    DEFAULT_EPISODES=$(( PART_END > PART_START ? PART_END - PART_START : 0 ))
  else
    # AlfWorldTask.load_tasks puts the integer-division remainder in the last shard.
    DEFAULT_EPISODES=$(( TOTAL_EPISODES / PART_NUM ))
    if (( PART_IDX == PART_NUM - 1 )); then
      DEFAULT_EPISODES=$(( DEFAULT_EPISODES + TOTAL_EPISODES % PART_NUM ))
    fi
  fi
else
  if (( PART_IDX != -1 )); then
    echo "PART_IDX must be -1 when PART_NUM=1." >&2
    exit 2
  fi
  BUNDLE_NAME="seed_${SEED}"
  DEFAULT_EPISODES=${TOTAL_EPISODES}
fi
EPISODES="${EPISODES:-${DEFAULT_EPISODES}}"
if (( EPISODES < 1 || EPISODES > DEFAULT_EPISODES )); then
  echo "EPISODES must be between 1 and ${DEFAULT_EPISODES} for this shard." >&2
  exit 2
fi
BUNDLE_DIR="${OUTPUT_ROOT%/}/${BENCHMARK}/${BUNDLE_NAME}"
if [[ -e "${BUNDLE_DIR}/summary.json" || -e "${BUNDLE_DIR}/trajectories.jsonl" ]]; then
  echo "Refusing to overwrite existing rollout bundle: ${BUNDLE_DIR}" >&2
  exit 2
fi
mkdir -p "${BUNDLE_DIR}"

export PYTHONPATH="${ROOT}/src:${DMPO_ROOT}:${DMPO_ROOT}/envs/webshop/src:${PYTHONPATH:-}"
export ALFWORLD_DATA="${DMPO_ROOT}/eval_agent/data/alfworld"

"${VENV}/bin/python" -m tbrm_alignment.eval_qwen_dmpo_baseline \
  --benchmark "${BENCHMARK}" \
  --trajectory-benchmark "${TRAJECTORY_BENCHMARK}" \
  --split train \
  --episodes "${EPISODES}" \
  --seed "${SEED}" \
  --part-num "${PART_NUM}" \
  --part-idx "${PART_IDX}" \
  --dmpo-root "${DMPO_ROOT}" \
  --output-dir "${BUNDLE_DIR}" \
  --offline-trajectory-file "${BUNDLE_DIR}/trajectories.jsonl" \
  --generator-model "${GENERATOR_MODEL}" \
  --generator-api-base-url "${GENERATOR_API_BASE_URL}" \
  --generator-api-key "${GENERATOR_API_KEY}" \
  --require-base-generator \
  --max-new-tokens "${MAX_NEW_TOKENS}" \
  --environment-command-limit "${ENVIRONMENT_COMMAND_LIMIT}" \
  --critic-history-window-messages "${CRITIC_HISTORY_WINDOW_MESSAGES}" \
  --generator-history-window-messages "${GENERATOR_HISTORY_WINDOW_MESSAGES}" \
  "${BENCHMARK_FLAGS[@]}"

echo "rollout_bundle=${BUNDLE_DIR}"
