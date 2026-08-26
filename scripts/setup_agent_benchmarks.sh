#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${TBRM_EXPERIMENT_VENV:-${ROOT}/.venv-experiments}"
PYTHON_BIN="${TBRM_BASE_PYTHON:-python3}"
DMPO_ROOT="${DMPO_ROOT:-${ROOT}/benchmark_deps/DMPO}"
DMPO_REVISION="${DMPO_REVISION:-64f484515aea7a6e0232b3bf1847eb485a2effb0}"
ARTIFACT_ROOT="${TBRM_BENCHMARK_ARTIFACTS:-${ROOT}/artifacts/stochastic-tbrm-agent-benchmarks}"
HF_REVISION="${TBRM_BENCHMARK_REVISION:-be3161dd9c247d604cd494f37f59c728ac6591dc}"
ALFWORLD_DATA_DIR="${DMPO_ROOT}/eval_agent/data/alfworld"

if [[ ! -d "${DMPO_ROOT}/.git" ]]; then
  if [[ -e "${DMPO_ROOT}" ]]; then
    echo "DMPO_ROOT exists but is not a Git checkout: ${DMPO_ROOT}" >&2
    exit 2
  fi
  mkdir -p "$(dirname "${DMPO_ROOT}")"
  git clone https://github.com/swt-user/DMPO "${DMPO_ROOT}"
  git -C "${DMPO_ROOT}" checkout --detach "${DMPO_REVISION}"
fi
DMPO_CURRENT_REVISION="$(git -C "${DMPO_ROOT}" rev-parse HEAD)"
if [[ "${DMPO_CURRENT_REVISION}" != "${DMPO_REVISION}" ]]; then
  echo "DMPO checkout is ${DMPO_CURRENT_REVISION}; expected ${DMPO_REVISION}." >&2
  echo "Use a clean checkout at DMPO_ROOT or set DMPO_REVISION explicitly." >&2
  exit 2
fi

if [[ ! -x "${VENV}/bin/python" ]]; then
  "${PYTHON_BIN}" -m venv --system-site-packages "${VENV}"
fi

"${VENV}/bin/python" -m pip install --upgrade pip wheel
if ! "${VENV}/bin/python" -c 'import torch; assert torch.cuda.is_available()'; then
  "${VENV}/bin/python" -m pip install \
    --index-url https://download.pytorch.org/whl/cu128 \
    "torch==2.9.0+cu128"
fi

"${VENV}/bin/python" -m pip install \
  "numpy<2" \
  "transformers==5.15.0" \
  "peft==0.19.1" \
  "accelerate==1.13.0" \
  "huggingface-hub>=1.5.0,<2" \
  "scienceworld==1.1.3" \
  "textworld[pddl]>=1.7,<2" \
  "httpx>=0.24" \
  "pyyaml>=6" \
  "gdown>=5" \
  -e "${ROOT}"
"${VENV}/bin/python" -m pip install --no-deps "alfworld==0.4.2"

mkdir -p "${ARTIFACT_ROOT}" "${ROOT}/.cache/huggingface"
HF_HOME="${HF_HOME:-${ROOT}/.cache/huggingface}" \
"${VENV}/bin/python" - "${ARTIFACT_ROOT}" "${HF_REVISION}" <<'PY'
from huggingface_hub import snapshot_download
import sys

snapshot_download(
    repo_id="ehwkang/stochastic-tbrm-agent-benchmarks",
    revision=sys.argv[2],
    local_dir=sys.argv[1],
    allow_patterns=[
        "README.md",
        "manifest.json",
        "tbrm/scienceworld/*",
        "tbrm/alfworld/*",
        "dmpo-qwen35/scienceworld/*",
        "dmpo-qwen35/alfworld/*",
    ],
)
PY

if [[ "${TBRM_DOWNLOAD_BASE_MODELS:-1}" == "1" ]]; then
  HF_HOME="${HF_HOME:-${ROOT}/.cache/huggingface}" \
  HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}" \
  "${VENV}/bin/python" - <<'PY'
from huggingface_hub import snapshot_download

models = {
    "Skywork/Skywork-Reward-V2-Llama-3.1-8B": "cba2f842f3f1af2f1b2f0d35e794d789976390c5",
    "Qwen/Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
}
for repo_id, revision in models.items():
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model", "*.py"],
    )
PY
fi

if [[ ! -d "${ALFWORLD_DATA_DIR}/json_2.1.1" ]]; then
  mkdir -p "${ALFWORLD_DATA_DIR}"
  archive="${ALFWORLD_DATA_DIR}/alfworld_data.zip"
  "${VENV}/bin/gdown" \
    "https://drive.google.com/uc?id=1y7Vqeo0_xm9d3I07vZaP6qbPFtyuJ6kI" \
    --output "${archive}"
  unzip -n -q "${archive}" -d "${ALFWORLD_DATA_DIR}"
fi

export PYTHONPATH="${ROOT}/src:${DMPO_ROOT}:${DMPO_ROOT}/envs/webshop/src:${PYTHONPATH:-}"
export ALFWORLD_DATA="${ALFWORLD_DATA_DIR}"
"${VENV}/bin/python" "${ROOT}/scripts/check_agent_benchmarks.py" \
  --artifact-root "${ARTIFACT_ROOT}" \
  --dmpo-root "${DMPO_ROOT}" \
  --smoke-simulators
