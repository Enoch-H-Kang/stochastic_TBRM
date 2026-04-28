"""Prepare DMPO ReAct trajectories for offline stochastic-TBRM training."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .dmpo_adapter import dmpo_config_from_dict, load_dmpo_react_trajectories
from .offline_data import summarize_trajectories, write_trajectory_jsonl
from .runtime import dump_json, load_yaml_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Training YAML config containing a dataset block.")
    parser.add_argument("--benchmark-name", help="DMPO benchmark: WebShop, ScienceWorld, or ALFWorld.")
    parser.add_argument("--data-file", help="Source DMPO SFT/preference JSON file.")
    parser.add_argument("--output-file", help="Prepared stochastic-TBRM JSONL path.")
    parser.add_argument(
        "--source-format",
        choices=("auto", "sft", "preference"),
        default="auto",
        help="Source JSON layout.",
    )
    parser.add_argument("--default-label", type=float)
    parser.add_argument("--max-trajectories", type=int)
    parser.add_argument("--shuffle-seed", type=int)
    parser.add_argument("--skip-unknown-actions", action="store_true")
    return parser.parse_args()


def dataset_config_from_args(args: argparse.Namespace) -> dict[str, Any]:
    if args.config:
        config = load_yaml_config(args.config)
        dataset_cfg = dict(config.get("dataset", {}))
    else:
        dataset_cfg = {"name": "dmpo_react"}

    overrides = {
        "benchmark_name": args.benchmark_name,
        "data_file": args.data_file,
        "prepared_file": args.output_file,
        "source_format": args.source_format if args.source_format != "auto" else None,
        "default_label": args.default_label,
        "max_trajectories": args.max_trajectories,
        "shuffle_seed": args.shuffle_seed,
    }
    for key, value in overrides.items():
        if value is not None:
            dataset_cfg[key] = value
    if args.skip_unknown_actions:
        dataset_cfg["skip_unknown_actions"] = True

    if "data_file" not in dataset_cfg:
        raise ValueError("Missing data_file. Pass --data-file or set dataset.data_file.")
    if "prepared_file" not in dataset_cfg:
        raise ValueError("Missing output path. Pass --output-file or set dataset.prepared_file.")
    return dataset_cfg


def main() -> None:
    args = parse_args()
    dataset_cfg = dataset_config_from_args(args)
    output_path = Path(dataset_cfg["prepared_file"]).expanduser()
    trajectories = load_dmpo_react_trajectories(dmpo_config_from_dict(dataset_cfg))
    count = write_trajectory_jsonl(output_path, trajectories)
    summary = summarize_trajectories(trajectories)
    summary["source"] = str(Path(dataset_cfg["data_file"]).expanduser())
    dump_json(output_path.with_suffix(output_path.suffix + ".summary.json"), summary)
    print(
        f"Wrote {count} trajectories and {summary['transitions']} transitions "
        f"to {output_path}"
    )


if __name__ == "__main__":
    main()
