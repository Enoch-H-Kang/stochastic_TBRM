#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/ehwkang/TBRM"
VENV="${ROOT}/.venv-userrl"
export PYTHONPATH="${ROOT}/src"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
export HF_HOME="${HF_HOME:-/mnt/sdb1/ehwkang/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HUB_CACHE}}"

source "${VENV}/bin/activate"
mkdir -p "${HF_HUB_CACHE}"

for benchmark in webshop scienceworld alfworld; do
  config="${ROOT}/configs/dmpo/smoke_${benchmark}.yaml"
  run_dir="/tmp/tbrm_dmpo_smoke/${benchmark}"
  rm -rf "${run_dir}"
  python -m tbrm_alignment.prepare_dmpo_offline_tbrm --config "${config}"
  python -m tbrm_alignment.train_offline_stochastic_tbrm \
    --config "${config}" \
    --output-dir "${run_dir}" \
    --force-rebuild-dataset
done
