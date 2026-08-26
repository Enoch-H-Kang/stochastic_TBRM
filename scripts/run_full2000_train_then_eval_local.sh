#!/usr/bin/env bash
set -euo pipefail

BENCHMARK="${1:?usage: $0 <webshop|scienceworld|alfworld> <gpu> <split> <episodes>}"
GPU="${2:?usage: $0 <webshop|scienceworld|alfworld> <gpu> <split> <episodes>}"
if [[ "${GPU}" != "0" && "${GPU}" != "1" ]]; then
  echo "GPU must be physical GPU 0 or 1; got ${GPU}." >&2
  exit 2
fi
SPLIT="${3:?usage: $0 <webshop|scienceworld|alfworld> <gpu> <split> <episodes>}"
EPISODES="${4:?usage: $0 <webshop|scienceworld|alfworld> <gpu> <split> <episodes>}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${ROOT}/configs/dmpo/local/full2000_${BENCHMARK}.yaml"
RUN_DIR="${ROOT}/runs/full2000_skywork_reward_v2_llama3_1_8b_stochastic_tbrm_dmpo_${BENCHMARK}"
DMPO_ROOT="${ROOT}/benchmark_deps/DMPO"
GENERATOR_MODEL="${GENERATOR_MODEL:-Qwen/Qwen3.5-4B}"
OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://localhost:8000/v1}"
OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"

export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONPATH="${ROOT}/src:${DMPO_ROOT}:${DMPO_ROOT}/envs/webshop/src:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-${ROOT}/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1

mkdir -p "${RUN_DIR}"

echo "[$(date -Iseconds)] training ${BENCHMARK} on GPU ${GPU}"
"${ROOT}/.venv/bin/python" -m tbrm_alignment.train_offline_stochastic_tbrm \
  --config "${CONFIG}" \
  --output-dir "${RUN_DIR}" \
  >"${RUN_DIR}/train.log" 2>&1

echo "[$(date -Iseconds)] offline checkpoint eval ${BENCHMARK}"
"${ROOT}/.venv/bin/python" -m tbrm_alignment.eval_offline_stochastic_tbrm \
  --config "${CONFIG}" \
  --checkpoint-dir "${RUN_DIR}/final_checkpoint" \
  --output-dir "${RUN_DIR}/final_checkpoint/offline_eval_200" \
  --max-trajectories 200 \
  --selection random \
  >"${RUN_DIR}/offline_eval_200.log" 2>&1

ONLINE_OUT="${RUN_DIR}/final_checkpoint/dmpo_${BENCHMARK}_${SPLIT}_eval_${EPISODES}"
PREREQ_REPORT="${RUN_DIR}/online_eval_prereq_report.txt"
{
  echo "benchmark=${BENCHMARK}"
  echo "split=${SPLIT}"
  echo "episodes=${EPISODES}"
  echo "generator_model=${GENERATOR_MODEL}"
  echo "openai_base_url=${OPENAI_BASE_URL}"
  echo "timestamp=$(date -Iseconds)"
} >"${PREREQ_REPORT}"

if ! "${ROOT}/.venv/bin/python" - <<'PY' "${OPENAI_BASE_URL}" "${OPENAI_API_KEY}" >>"${PREREQ_REPORT}" 2>&1
import httpx
import sys

base_url, api_key = sys.argv[1], sys.argv[2]
headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
response = httpx.get(f"{base_url.rstrip('/')}/models", headers=headers, timeout=10.0)
response.raise_for_status()
print("qwen_endpoint=ok")
PY
then
  echo "online_eval=blocked: Qwen OpenAI-compatible endpoint is not reachable" >>"${PREREQ_REPORT}"
  exit 0
fi

if [[ "${BENCHMARK}" == "webshop" ]]; then
  if [[ ! -d "${DMPO_ROOT}/envs/webshop/search_index" ]]; then
    echo "online_eval=blocked: missing WebShop search_index" >>"${PREREQ_REPORT}"
    exit 0
  fi
fi

if [[ "${BENCHMARK}" == "alfworld" ]]; then
  if [[ ! -d "${DMPO_ROOT}/eval_agent/data/alfworld/json_2.1.1" ]]; then
    echo "online_eval=blocked: missing ALFWorld json_2.1.1 data" >>"${PREREQ_REPORT}"
    exit 0
  fi
fi

echo "[$(date -Iseconds)] online DMPO eval ${BENCHMARK} ${SPLIT} ${EPISODES}"
"${ROOT}/.venv/bin/python" -m tbrm_alignment.eval_dmpo_benchmark \
  --config "${CONFIG}" \
  --checkpoint-dir "${RUN_DIR}/final_checkpoint" \
  --benchmark "${BENCHMARK}" \
  --split "${SPLIT}" \
  --episodes "${EPISODES}" \
  --output-dir "${ONLINE_OUT}" \
  --dmpo-root "${DMPO_ROOT}" \
  --generator-model "${GENERATOR_MODEL}" \
  --generator-api-base-url "${OPENAI_BASE_URL}" \
  --generator-api-key "${OPENAI_API_KEY}" \
  >"${RUN_DIR}/online_eval_${SPLIT}_${EPISODES}.log" 2>&1

echo "online_eval=complete" >>"${PREREQ_REPORT}"
