#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/ehwkang/TBRM"
VENV="${ROOT}/.venv-userrl"
BENCHMARK="${1:-${BENCHMARK:-webshop}}"
if [[ $# -gt 0 ]]; then
  shift
fi
SPLIT="${SPLIT:-test}"
EPISODES="${EPISODES:-20}"
GENERATOR_MODEL="${GENERATOR_MODEL:-Qwen/Qwen3-4B-Instruct-2507}"
HF_HOME="${HF_HOME:-/mnt/sdb1/ehwkang/huggingface}"
HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"

case "${BENCHMARK}" in
  webshop|WebShop)
    CONFIG="${CONFIG:-${ROOT}/configs/dmpo/skywork_reward_v2_llama3_1_8b_stochastic_tbrm_webshop.yaml}"
    RUN_DIR="${RUN_DIR:-/mnt/sdb1/ehwkang/TBRM/runs/skywork_reward_v2_llama3_1_8b_stochastic_tbrm_dmpo_webshop}"
    ;;
  scienceworld|ScienceWorld|sciworld|SciWorld)
    CONFIG="${CONFIG:-${ROOT}/configs/dmpo/skywork_reward_v2_llama3_1_8b_stochastic_tbrm_scienceworld.yaml}"
    RUN_DIR="${RUN_DIR:-/mnt/sdb1/ehwkang/TBRM/runs/skywork_reward_v2_llama3_1_8b_stochastic_tbrm_dmpo_scienceworld}"
    ;;
  alfworld|ALFWorld)
    CONFIG="${CONFIG:-${ROOT}/configs/dmpo/skywork_reward_v2_llama3_1_8b_stochastic_tbrm_alfworld.yaml}"
    RUN_DIR="${RUN_DIR:-/mnt/sdb1/ehwkang/TBRM/runs/skywork_reward_v2_llama3_1_8b_stochastic_tbrm_dmpo_alfworld}"
    ;;
  *)
    echo "Unknown DMPO benchmark '${BENCHMARK}'. Use webshop, scienceworld, or alfworld." >&2
    exit 2
    ;;
esac

CHECKPOINT_DIR="${CHECKPOINT_DIR:-${RUN_DIR}/final_checkpoint}"
OUTPUT_DIR="${OUTPUT_DIR:-${CHECKPOINT_DIR}/dmpo_${BENCHMARK}_${SPLIT}_eval_${EPISODES}}"

source "${VENV}/bin/activate"
export PYTHONPATH="${ROOT}/src:${ROOT}/benchmark_deps/DMPO:${ROOT}/benchmark_deps/DMPO/envs/webshop/src"
export HF_HOME
export HF_HUB_CACHE
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HUB_CACHE}}"

python -m tbrm_alignment.eval_dmpo_benchmark \
  --config "${CONFIG}" \
  --checkpoint-dir "${CHECKPOINT_DIR}" \
  --benchmark "${BENCHMARK}" \
  --split "${SPLIT}" \
  --episodes "${EPISODES}" \
  --output-dir "${OUTPUT_DIR}" \
  --generator-model "${GENERATOR_MODEL}" \
  "$@"
