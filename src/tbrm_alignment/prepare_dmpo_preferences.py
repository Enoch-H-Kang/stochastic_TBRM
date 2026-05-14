"""Build Qwen DMPO preference pairs from stochastic-TBRM trajectory JSONL."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
from typing import Any

from .offline_data import load_trajectory_jsonl
from .runtime import dump_json
from .stochastic_tbrm import TrajectoryExample, TurnTransition


@dataclass(frozen=True)
class PreferenceTurn:
    state_text: str
    action_text: str
    turn_index: int


@dataclass(frozen=True)
class PreferencePair:
    task_id: str
    chosen_reward: float
    rejected_reward: float
    chosen_episode_id: str
    rejected_episode_id: str
    chosen: list[PreferenceTurn]
    rejected: list[PreferenceTurn]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chosen-trajectories", required=True)
    parser.add_argument("--rejected-trajectories", required=True, action="append")
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-reward-margin", type=float, default=1e-6)
    parser.add_argument("--max-pairs", type=int)
    parser.add_argument("--shuffle-seed", type=int, default=42)
    parser.add_argument(
        "--no-symmetric",
        action="store_true",
        help="Skip online trajectories that outperform the nominal chosen trajectory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    chosen_trajectories = load_trajectory_jsonl(args.chosen_trajectories)
    rejected_trajectories: list[TrajectoryExample] = []
    for path in args.rejected_trajectories:
        rejected_trajectories.extend(load_trajectory_jsonl(path))

    chosen_by_task = _best_by_task(chosen_trajectories)
    pairs: list[PreferencePair] = []
    skipped = {
        "missing_chosen": 0,
        "empty_chosen": 0,
        "empty_rejected": 0,
        "small_margin": 0,
    }
    for rejected in rejected_trajectories:
        chosen = chosen_by_task.get(str(rejected.task_id))
        if chosen is None:
            skipped["missing_chosen"] += 1
            continue
        if not chosen.transitions:
            skipped["empty_chosen"] += 1
            continue
        if not rejected.transitions:
            skipped["empty_rejected"] += 1
            continue

        chosen_reward = float(chosen.total_reward)
        rejected_reward = float(rejected.total_reward)
        if rejected_reward > chosen_reward and not args.no_symmetric:
            chosen, rejected = rejected, chosen
            chosen_reward, rejected_reward = rejected_reward, chosen_reward

        if chosen_reward <= rejected_reward + args.min_reward_margin:
            skipped["small_margin"] += 1
            continue
        pairs.append(_pair_from_trajectories(chosen, rejected, chosen_reward, rejected_reward))

    random.Random(args.shuffle_seed).shuffle(pairs)
    if args.max_pairs is not None:
        pairs = pairs[: args.max_pairs]

    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for pair in pairs:
            handle.write(json.dumps(_pair_to_record(pair), sort_keys=True) + "\n")

    rewards = [pair.chosen_reward - pair.rejected_reward for pair in pairs]
    dump_json(
        output_path.with_suffix(output_path.suffix + ".summary.json"),
        {
            "chosen_trajectories": str(Path(args.chosen_trajectories).expanduser().resolve()),
            "rejected_trajectories": [
                str(Path(path).expanduser().resolve()) for path in args.rejected_trajectories
            ],
            "output": str(output_path),
            "pairs": len(pairs),
            "skipped": skipped,
            "avg_reward_margin": sum(rewards) / len(rewards) if rewards else 0.0,
            "min_reward_margin": min(rewards) if rewards else 0.0,
            "max_reward_margin": max(rewards) if rewards else 0.0,
        },
    )
    print(f"Wrote {len(pairs)} preference pairs to {output_path}")


def _best_by_task(trajectories: list[TrajectoryExample]) -> dict[str, TrajectoryExample]:
    best: dict[str, TrajectoryExample] = {}
    for trajectory in trajectories:
        task_id = str(trajectory.task_id)
        current = best.get(task_id)
        if current is None or float(trajectory.total_reward) > float(current.total_reward):
            best[task_id] = trajectory
    return best


def _pair_from_trajectories(
    chosen: TrajectoryExample,
    rejected: TrajectoryExample,
    chosen_reward: float,
    rejected_reward: float,
) -> PreferencePair:
    return PreferencePair(
        task_id=str(chosen.task_id),
        chosen_reward=chosen_reward,
        rejected_reward=rejected_reward,
        chosen_episode_id=chosen.episode_id,
        rejected_episode_id=rejected.episode_id,
        chosen=_turns(chosen.transitions),
        rejected=_turns(rejected.transitions),
    )


def _turns(transitions: tuple[TurnTransition, ...]) -> list[PreferenceTurn]:
    return [
        PreferenceTurn(
            state_text=transition.state_text,
            action_text=transition.action_text,
            turn_index=int(transition.turn_index),
        )
        for transition in transitions
        if transition.action_text.strip()
    ]


def _pair_to_record(pair: PreferencePair) -> dict[str, Any]:
    return {
        "task_id": pair.task_id,
        "chosen_reward": pair.chosen_reward,
        "rejected_reward": pair.rejected_reward,
        "chosen_episode_id": pair.chosen_episode_id,
        "rejected_episode_id": pair.rejected_episode_id,
        "chosen": [asdict(turn) for turn in pair.chosen],
        "rejected": [asdict(turn) for turn in pair.rejected],
    }


if __name__ == "__main__":
    main()
