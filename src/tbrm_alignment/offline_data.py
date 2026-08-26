"""JSONL serialization helpers for offline stochastic-TBRM trajectories."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from .action_schema import MacroAction, UNIVERSAL_ACTION_ORDER
from .stochastic_tbrm import TrajectoryExample, TurnTransition


def transition_to_record(transition: TurnTransition) -> dict[str, Any]:
    return {
        "benchmark_name": transition.benchmark_name,
        "episode_id": transition.episode_id,
        "task_id": transition.task_id,
        "turn_index": transition.turn_index,
        "state_text": transition.state_text,
        "next_state_text": transition.next_state_text,
        "action_type": transition.action_type.value,
        "action_id": transition.action_id,
        "action_text": transition.action_text,
        "action_payload_text": transition.action_payload_text,
        "valid_action_ids": list(transition.valid_action_ids),
        "next_valid_action_ids": list(transition.next_valid_action_ids),
        "reward": transition.reward,
        "done": transition.done,
        "metadata": transition.metadata,
    }


def transition_from_record(record: dict[str, Any]) -> TurnTransition:
    action_type = MacroAction(str(record["action_type"]))
    action_id = int(
        record.get("action_id", UNIVERSAL_ACTION_ORDER.index(action_type))
    )
    return TurnTransition(
        benchmark_name=str(record["benchmark_name"]),
        episode_id=str(record["episode_id"]),
        task_id=None if record.get("task_id") is None else str(record["task_id"]),
        turn_index=int(record["turn_index"]),
        state_text=str(record["state_text"]),
        next_state_text=str(record["next_state_text"]),
        action_type=action_type,
        action_id=action_id,
        action_text=str(record["action_text"]),
        action_payload_text=str(record.get("action_payload_text", "")),
        valid_action_ids=tuple(int(item) for item in record["valid_action_ids"]),
        next_valid_action_ids=tuple(
            int(item) for item in record["next_valid_action_ids"]
        ),
        reward=float(record.get("reward", 0.0)),
        done=bool(record.get("done", False)),
        metadata=dict(record.get("metadata", {})),
    )


def trajectory_to_record(trajectory: TrajectoryExample) -> dict[str, Any]:
    return {
        "benchmark_name": trajectory.benchmark_name,
        "episode_id": trajectory.episode_id,
        "task_id": trajectory.task_id,
        "trajectory_label": trajectory.trajectory_label,
        "total_reward": trajectory.total_reward,
        "success": trajectory.success,
        "transitions": [
            transition_to_record(transition)
            for transition in trajectory.transitions
        ],
    }


def trajectory_from_record(record: dict[str, Any]) -> TrajectoryExample:
    return TrajectoryExample(
        benchmark_name=str(record["benchmark_name"]),
        episode_id=str(record["episode_id"]),
        task_id=None if record.get("task_id") is None else str(record["task_id"]),
        transitions=tuple(
            transition_from_record(item)
            for item in record.get("transitions", [])
        ),
        trajectory_label=float(record["trajectory_label"]),
        total_reward=float(record.get("total_reward", record["trajectory_label"])),
        success=bool(record.get("success", False)),
    )


def write_trajectory_jsonl(
    path: str | Path,
    trajectories: Iterable[TrajectoryExample],
) -> int:
    output_path = Path(path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for trajectory in trajectories:
            handle.write(
                json.dumps(
                    trajectory_to_record(trajectory),
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
            count += 1
    return count


def append_trajectory_jsonl(
    path: str | Path,
    trajectory: TrajectoryExample,
) -> None:
    """Append one completed trajectory and flush it to durable storage."""

    output_path = Path(path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                trajectory_to_record(trajectory),
                ensure_ascii=False,
                sort_keys=True,
            )
            + "\n"
        )
        handle.flush()


def load_trajectory_jsonl(path: str | Path) -> list[TrajectoryExample]:
    input_path = Path(path).expanduser()
    trajectories: list[TrajectoryExample] = []
    with input_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                trajectories.append(trajectory_from_record(json.loads(line)))
            except Exception as exc:  # noqa: BLE001
                raise ValueError(
                    f"Invalid trajectory JSONL record at {input_path}:{line_number}"
                ) from exc
    return trajectories


def summarize_trajectories(
    trajectories: Iterable[TrajectoryExample],
) -> dict[str, Any]:
    items = list(trajectories)
    action_counts: dict[str, int] = {}
    benchmark_counts: dict[str, int] = {}
    transition_count = 0
    for trajectory in items:
        benchmark_counts[trajectory.benchmark_name] = (
            benchmark_counts.get(trajectory.benchmark_name, 0) + 1
        )
        transition_count += len(trajectory.transitions)
        for transition in trajectory.transitions:
            action = transition.action_type.value
            action_counts[action] = action_counts.get(action, 0) + 1

    if not items:
        return {
            "trajectories": 0,
            "transitions": 0,
            "avg_label": 0.0,
            "avg_reward": 0.0,
            "success_rate": 0.0,
            "avg_transitions": 0.0,
            "action_counts": action_counts,
            "benchmark_counts": benchmark_counts,
        }

    return {
        "trajectories": len(items),
        "transitions": transition_count,
        "avg_label": sum(item.trajectory_label for item in items) / len(items),
        "avg_reward": sum(item.total_reward for item in items) / len(items),
        "success_rate": sum(1 for item in items if item.success) / len(items),
        "avg_transitions": transition_count / len(items),
        "action_counts": dict(sorted(action_counts.items())),
        "benchmark_counts": dict(sorted(benchmark_counts.items())),
    }
