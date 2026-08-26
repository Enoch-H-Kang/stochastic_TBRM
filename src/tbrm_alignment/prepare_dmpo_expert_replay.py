"""Prepare canonical, held-out-safe DMPO expert replay for stochastic-TBRM."""

from __future__ import annotations

import argparse
from pathlib import Path

from .dmpo_adapter import DMPODatasetConfig, load_dmpo_react_trajectories
from .offline_data import write_trajectory_jsonl
from .prepare_outcome_diverse_replay import prepare_replay


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, choices=("scienceworld", "alfworld"))
    parser.add_argument(
        "--action-abstraction",
        default="phase",
        choices=("coarse", "refined", "phase"),
    )
    parser.add_argument("--dmpo-root", default="benchmark_deps/DMPO")
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--report-file")
    parser.add_argument("--history-window-messages", type=int, default=2)
    return parser.parse_args()


def _benchmark_name(benchmark: str, abstraction: str) -> str:
    prefix = "ScienceWorld" if benchmark == "scienceworld" else "ALFWorld"
    return prefix if abstraction == "coarse" else f"{prefix}{abstraction.title()}"


def main() -> None:
    args = parse_args()
    root = Path(args.dmpo_root).expanduser().resolve()
    output = Path(args.output_file).expanduser().resolve()
    report = (
        Path(args.report_file).expanduser().resolve()
        if args.report_file
        else output.with_suffix(output.suffix + ".report.json")
    )
    raw_data = root / "data" / (
        "sciworld_sft.json" if args.benchmark == "scienceworld" else "alfworld_sft.json"
    )
    config = DMPODatasetConfig(
        benchmark_name=_benchmark_name(args.benchmark, args.action_abstraction),
        data_file=str(raw_data),
        source_format="sft",
        default_label=1.0,
        history_window_messages=args.history_window_messages,
        state_features=("memory",),
    )
    trajectories = load_dmpo_react_trajectories(config)
    unfiltered = output.with_name(f".{output.name}.unfiltered")
    write_trajectory_jsonl(unfiltered, trajectories)
    try:
        prepared = prepare_replay(
            benchmark=args.benchmark,
            expert_path=unfiltered,
            rollout_dirs=[],
            dmpo_root=root,
            output_path=output,
            report_path=report,
            require_outcome_diversity=False,
        )
    finally:
        unfiltered.unlink(missing_ok=True)
    print(prepared)


if __name__ == "__main__":
    main()
