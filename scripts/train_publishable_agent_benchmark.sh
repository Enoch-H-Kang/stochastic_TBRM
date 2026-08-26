#!/usr/bin/env bash
set -euo pipefail

BENCHMARK="${1:?usage: $0 <scienceworld|alfworld> [output-dir]}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${TBRM_EXPERIMENT_VENV:-${ROOT}/.venv-experiments}"
VISIBLE_GPUS="${CUDA_VISIBLE_DEVICES:-}"
if [[ "${VISIBLE_GPUS}" != "0" && "${VISIBLE_GPUS}" != "1" && "${VISIBLE_GPUS}" != "0,1" ]]; then
  echo "Set CUDA_VISIBLE_DEVICES explicitly to 0, 1, or 0,1; physical GPU 2 is forbidden." >&2
  exit 2
fi

case "${BENCHMARK}" in
  scienceworld|alfworld) ;;
  *) echo "Unknown benchmark: ${BENCHMARK}" >&2; exit 2 ;;
esac

CONFIG="${ROOT}/configs/agent_benchmarks/train_${BENCHMARK}_phase.yaml"
OUTPUT_DIR="${2:-${ROOT}/runs/publishable/${BENCHMARK}_phase}"
if [[ -e "${OUTPUT_DIR}/metrics.jsonl" || -e "${OUTPUT_DIR}/final_checkpoint" ]]; then
  echo "Refusing to mix a new run with existing training output: ${OUTPUT_DIR}" >&2
  exit 2
fi
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-${ROOT}/.cache/huggingface}"
export TBRM_ATTENTION_BACKEND="${TBRM_ATTENTION_BACKEND:-math}"

cd "${ROOT}"
TRAIN_ARGS=(
  -m tbrm_alignment.train_offline_stochastic_tbrm
  --config "${CONFIG}"
  --output-dir "${OUTPUT_DIR}"
)
if [[ -n "${INITIAL_CHECKPOINT_DIR:-}" ]]; then
  TRAIN_ARGS+=(--checkpoint-dir "${INITIAL_CHECKPOINT_DIR}")
fi
if [[ "${SKIP_WARM_START:-0}" == "1" ]]; then
  TRAIN_ARGS+=(--skip-warm-start)
fi
if [[ "${RESUME_TRAINING_STATE:-0}" == "1" ]]; then
  TRAIN_ARGS+=(--resume-training-state)
fi
exec "${VENV}/bin/python" "${TRAIN_ARGS[@]}"
