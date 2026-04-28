"""Evaluate a stochastic-TBRM checkpoint on static offline trajectories."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import random
from typing import Any

import torch

from .dmpo_adapter import dmpo_config_from_dict, load_dmpo_react_trajectories
from .offline_data import load_trajectory_jsonl, summarize_trajectories
from .runtime import build_model_from_config, dump_json, load_yaml_config, set_global_seed
from .sotopia_pi_adapter import (
    load_sotopia_pi_trajectories,
    sotopia_pi_config_from_dict,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to the training YAML config.")
    parser.add_argument("--checkpoint-dir", required=True, help="Checkpoint directory to evaluate.")
    parser.add_argument("--output-dir", help="Directory for summary.json and predictions.jsonl.")
    parser.add_argument(
        "--max-trajectories",
        type=int,
        default=500,
        help="Maximum trajectories to evaluate. Use 0 for all trajectories.",
    )
    parser.add_argument(
        "--selection",
        choices=("random", "head", "tail"),
        default="random",
        help="How to select trajectories when --max-trajectories is smaller than the dataset.",
    )
    parser.add_argument("--seed", type=int, help="Optional selection seed override.")
    return parser.parse_args()


def load_offline_trajectories(config: dict[str, Any]):
    dataset_cfg = dict(config.get("dataset", {}))
    dataset_name = str(dataset_cfg.get("name", "sotopia_pi")).strip().lower()
    prepared_file = dataset_cfg.get("prepared_file")
    prepared_path = Path(prepared_file).expanduser() if prepared_file else None
    if prepared_path is not None and prepared_path.exists():
        trajectories = load_trajectory_jsonl(prepared_path)
        source = str(prepared_path)
    elif dataset_name in {"sotopia_pi", "sotopia-pi", "sotopia"}:
        trajectories = load_sotopia_pi_trajectories(
            sotopia_pi_config_from_dict(dataset_cfg)
        )
        source = str(dataset_cfg.get("data_file") or dataset_cfg.get("repo_id", "cmu-lti/sotopia-pi"))
    elif dataset_name in {"dmpo", "dmpo_react", "dmpo-react"}:
        trajectories = load_dmpo_react_trajectories(
            dmpo_config_from_dict(dataset_cfg)
        )
        source = str(dataset_cfg.get("data_file"))
    elif dataset_name in {"prepared_jsonl", "trajectory_jsonl", "jsonl"}:
        data_file = dataset_cfg.get("data_file") or dataset_cfg.get("prepared_file")
        if not data_file:
            raise ValueError(
                f"Offline dataset '{dataset_name}' requires data_file or prepared_file."
            )
        source_path = Path(data_file).expanduser()
        trajectories = load_trajectory_jsonl(source_path)
        source = str(source_path)
    else:
        raise ValueError(f"Unsupported offline dataset '{dataset_name}'.")
    return trajectories, source


def select_trajectories(trajectories, *, max_trajectories: int, selection: str, seed: int | None):
    if max_trajectories <= 0 or max_trajectories >= len(trajectories):
        return list(trajectories)
    if selection == "head":
        return list(trajectories[:max_trajectories])
    if selection == "tail":
        return list(trajectories[-max_trajectories:])
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(trajectories)), max_trajectories))
    return [trajectories[index] for index in indices]


def trajectory_prediction(model, trajectory, *, gamma: float) -> float:
    predicted = torch.zeros((), device=model.device)
    with torch.inference_mode():
        for index, transition in enumerate(trajectory.transitions):
            action_id = torch.tensor([transition.action_id], dtype=torch.long, device=model.device)
            q_value = model.selected_q_values([transition.state_text], action_id).squeeze(0)
            xi_value = model.selected_xi_values(
                [transition.state_text],
                action_id,
                detach_encoder=True,
            ).squeeze(0)
            predicted = predicted + (gamma**index) * (q_value - gamma * xi_value)
    return float(predicted.detach().cpu())


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys, strict=True))
    x_den = math.sqrt(sum((x - x_mean) ** 2 for x in xs))
    y_den = math.sqrt(sum((y - y_mean) ** 2 for y in ys))
    if x_den == 0.0 or y_den == 0.0:
        return 0.0
    return numerator / (x_den * y_den)


def ranks(values: list[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    result = [0.0] * len(values)
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][1] == ordered[index][1]:
            end += 1
        rank = 0.5 * (index + end - 1)
        for original_index, _ in ordered[index:end]:
            result[original_index] = rank
        index = end
    return result


def summarize_predictions(records: list[dict[str, Any]]) -> dict[str, Any]:
    labels = [float(record["label"]) for record in records]
    predictions = [float(record["prediction"]) for record in records]
    errors = [prediction - label for prediction, label in zip(predictions, labels, strict=True)]
    squared_errors = [error * error for error in errors]
    absolute_errors = [abs(error) for error in errors]
    return {
        "trajectories": len(records),
        "label_mean": sum(labels) / len(labels) if labels else 0.0,
        "prediction_mean": sum(predictions) / len(predictions) if predictions else 0.0,
        "mse": sum(squared_errors) / len(squared_errors) if squared_errors else 0.0,
        "rmse": math.sqrt(sum(squared_errors) / len(squared_errors)) if squared_errors else 0.0,
        "mae": sum(absolute_errors) / len(absolute_errors) if absolute_errors else 0.0,
        "pearson": pearson(predictions, labels),
        "spearman": pearson(ranks(predictions), ranks(labels)) if records else 0.0,
    }


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    seed = args.seed
    if seed is None:
        seed = int(config.get("training", {}).get("seed", 42))
    set_global_seed(seed)

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path(args.checkpoint_dir) / "offline_eval"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    trajectories, source = load_offline_trajectories(config)
    selected = select_trajectories(
        trajectories,
        max_trajectories=args.max_trajectories,
        selection=args.selection,
        seed=seed,
    )

    model = build_model_from_config(config, checkpoint_dir=args.checkpoint_dir)
    model.eval()
    gamma = float(config.get("training", {}).get("gamma", 0.8))

    records_path = output_dir / "predictions.jsonl"
    records: list[dict[str, Any]] = []
    with records_path.open("w", encoding="utf-8") as handle:
        for index, trajectory in enumerate(selected):
            prediction = trajectory_prediction(model, trajectory, gamma=gamma)
            record = {
                "index": index,
                "episode_id": trajectory.episode_id,
                "task_id": trajectory.task_id,
                "label": trajectory.trajectory_label,
                "prediction": prediction,
                "success": trajectory.success,
                "transitions": len(trajectory.transitions),
            }
            records.append(record)
            handle.write(__import__("json").dumps(record, sort_keys=True) + "\n")

    dump_json(
        output_dir / "summary.json",
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "checkpoint_dir": str(Path(args.checkpoint_dir).resolve()),
            "dataset_source": source,
            "dataset_summary": summarize_trajectories(trajectories),
            "selection": {
                "method": args.selection,
                "seed": seed,
                "max_trajectories": args.max_trajectories,
            },
            "summary": summarize_predictions(records),
        },
    )


if __name__ == "__main__":
    main()
