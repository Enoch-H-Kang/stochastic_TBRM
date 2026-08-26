#!/usr/bin/env bash
set -euo pipefail

BENCHMARK="${1:?usage: $0 <scienceworld|alfworld> <expert-jsonl> <output-jsonl> <rollout-dir> [rollout-dir ...]}"
EXPERT_JSONL="${2:?usage: $0 <scienceworld|alfworld> <expert-jsonl> <output-jsonl> <rollout-dir> [rollout-dir ...]}"
OUTPUT_JSONL="${3:?usage: $0 <scienceworld|alfworld> <expert-jsonl> <output-jsonl> <rollout-dir> [rollout-dir ...]}"
shift 3
if [[ $# -eq 0 ]]; then
  echo "At least one rollout bundle directory is required." >&2
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${TBRM_EXPERIMENT_VENV:-${ROOT}/.venv-experiments}"
DMPO_ROOT="${DMPO_ROOT:-${ROOT}/benchmark_deps/DMPO}"
ROLLOUT_ARGS=()
for rollout_dir in "$@"; do
  ROLLOUT_ARGS+=(--rollout-dir "${rollout_dir}")
done

export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
"${VENV}/bin/python" -m tbrm_alignment.prepare_outcome_diverse_replay \
  --benchmark "${BENCHMARK}" \
  --expert-trajectories "${EXPERT_JSONL}" \
  --output-file "${OUTPUT_JSONL}" \
  --dmpo-root "${DMPO_ROOT}" \
  "${ROLLOUT_ARGS[@]}"
