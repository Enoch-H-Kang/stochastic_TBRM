#!/usr/bin/env python3
"""CPU-only preflight for publishable ScienceWorldPhase/ALFWorldPhase runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from tbrm_alignment.eval_dmpo_benchmark import validate_checkpoint_eval_contract
from tbrm_alignment.train_offline_stochastic_tbrm import (
    load_offline_trajectories,
    validate_offline_dataset_contract,
    validate_replay_audit_contract,
)


EXPECTED = {
    "scienceworld": {
        "benchmark_name": "ScienceWorldPhase",
        "dev_episodes": 194,
        "test_episodes": 211,
    },
    "alfworld": {
        "benchmark_name": "ALFWorldPhase",
        "dev_episodes": 140,
        "test_episodes": 134,
    },
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--allow-missing-replay",
        action="store_true",
        help="Validate configs before rollout merge exists; full preflight rejects this.",
    )
    args = parser.parse_args()
    root = Path(args.root).expanduser().resolve()
    report: dict[str, object] = {}
    for benchmark, expected in EXPECTED.items():
        train_path = root / f"configs/agent_benchmarks/train_{benchmark}_phase.yaml"
        eval_path = root / f"configs/agent_benchmarks/eval_{benchmark}_phase.yaml"
        train = yaml.safe_load(train_path.read_text(encoding="utf-8"))
        evaluation = yaml.safe_load(eval_path.read_text(encoding="utf-8"))
        train_dataset = train["dataset"]
        eval_dataset = evaluation["dataset"]
        expected_name = expected["benchmark_name"]
        require(train_dataset.get("benchmark_name") == expected_name, f"{benchmark} train schema")
        require(eval_dataset.get("benchmark_name") == expected_name, f"{benchmark} eval schema")
        require(train_dataset.get("require_outcome_diversity") is True, f"{benchmark} diversity gate")
        require(train_dataset.get("require_replay_audit") is True, f"{benchmark} replay audit gate")
        require(evaluation["evaluation"].get("split") == "dev", f"{benchmark} tuning split")
        require(
            int(evaluation["evaluation"].get("episodes", -1)) == expected["dev_episodes"],
            f"{benchmark} dev episode count",
        )
        require(int(evaluation["evaluation"].get("seed", -1)) == 42, f"{benchmark} eval seed")
        require(train["training"].get("q_optimizer") in {"adamw", "adafactor"}, f"{benchmark} Q optimizer")
        require(train["training"].get("xi_optimizer") in {"adamw", "adafactor"}, f"{benchmark} xi optimizer")

        replay_path = root / train_dataset["data_file"]
        replay_report: dict[str, object] = {"path": str(replay_path), "exists": replay_path.is_file()}
        if replay_path.is_file():
            dataset_cfg = dict(train_dataset)
            dataset_cfg["data_file"] = str(replay_path)
            trajectories, _ = load_offline_trajectories(dataset_cfg)
            validate_offline_dataset_contract(trajectories, dataset_cfg)
            validate_replay_audit_contract(dataset_cfg)
            replay_report["trajectories"] = len(trajectories)
            replay_report["outcomes"] = sorted({item.trajectory_label for item in trajectories})
        elif not args.allow_missing_replay:
            raise FileNotFoundError(f"Publishable replay is missing: {replay_path}")

        checkpoint = root / train["output"]["dir"] / "final_checkpoint"
        checkpoint_report: dict[str, object] = {
            "path": str(checkpoint),
            "exists": checkpoint.is_dir(),
        }
        if checkpoint.is_dir():
            validate_checkpoint_eval_contract(checkpoint, str(expected_name))
        report[benchmark] = {
            "benchmark_name": expected_name,
            "replay": replay_report,
            "checkpoint": checkpoint_report,
            "dev_episodes": expected["dev_episodes"],
            "test_episodes": expected["test_episodes"],
        }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
