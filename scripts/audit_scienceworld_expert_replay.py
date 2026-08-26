#!/usr/bin/env python3
"""Audit ScienceWorld expert commands against public current-state actions.

This script replays only the commands stored in the official SFT trajectories.
It never requests a gold path or reads simulator-private state.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from typing import Any

from scienceworld import ScienceWorldEnv

from tbrm_alignment.dmpo_adapter import infer_dmpo_macro_action
from tbrm_alignment.environment_actions import (
    commands_by_macro_action,
    public_environment_commands,
)


_ACTION_RE = re.compile(r"Action\s*:\s*(?P<action>.*)", re.IGNORECASE | re.DOTALL)
_INVALID_PATTERNS = (
    "no known action matches that input",
    "invalid action",
    "i don't understand",
    "i do not understand",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-file",
        default="benchmark_deps/DMPO/data/sciworld_sft.json",
    )
    parser.add_argument(
        "--dmpo-root",
        default="benchmark_deps/DMPO",
    )
    parser.add_argument(
        "--episodes-per-task",
        type=int,
        default=2,
        help="Stratified episodes per task family; 0 replays the full dataset.",
    )
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument(
        "--task-family-id",
        action="append",
        default=[],
        help="Optional numeric task-family id to include; may be repeated.",
    )
    parser.add_argument("--output", help="Optional JSON report path.")
    parser.add_argument("--max-example-errors", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dmpo_root = Path(args.dmpo_root).expanduser().resolve()
    records = json.loads(Path(args.data_file).expanduser().read_text(encoding="utf-8"))
    if args.task_family_id:
        allowed_task_ids = {str(item) for item in args.task_family_id}
        records = [
            record
            for record in records
            if str(record["id"]).split("_", 1)[0] in allowed_task_ids
        ]
    taskname_to_id = json.loads(
        (dmpo_root / "eval_agent/data/sciworld/taskname2id.json").read_text(
            encoding="utf-8"
        )
    )
    id_to_taskname = {str(value): key for key, value in taskname_to_id.items()}
    selected = stratified_records(
        records,
        episodes_per_task=args.episodes_per_task,
        max_episodes=args.max_episodes,
    )

    env = ScienceWorldEnv(
        "",
        serverPath=str(dmpo_root / "envs/scienceworld/scienceworld.jar"),
        envStepLimit=200,
    )
    report = audit_records(
        env,
        selected,
        id_to_taskname=id_to_taskname,
        max_example_errors=args.max_example_errors,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        output_path = Path(args.output).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")


def stratified_records(
    records: list[dict[str, Any]],
    *,
    episodes_per_task: int,
    max_episodes: int | None,
) -> list[dict[str, Any]]:
    if episodes_per_task <= 0:
        selected = list(records)
    else:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            grouped[str(record["id"]).split("_", 1)[0]].append(record)
        selected = []
        for task_id in sorted(grouped, key=int):
            candidates = grouped[task_id]
            if len(candidates) <= episodes_per_task:
                selected.extend(candidates)
                continue
            # Span each family's variation range instead of taking adjacent IDs.
            indices = {
                round(index * (len(candidates) - 1) / (episodes_per_task - 1))
                if episodes_per_task > 1
                else len(candidates) // 2
                for index in range(episodes_per_task)
            }
            selected.extend(candidates[index] for index in sorted(indices))
    if max_episodes is not None:
        selected = selected[: max(0, max_episodes)]
    return selected


def audit_records(
    env: ScienceWorldEnv,
    records: list[dict[str, Any]],
    *,
    id_to_taskname: dict[str, str],
    max_example_errors: int,
) -> dict[str, Any]:
    counters: Counter[str] = Counter()
    by_task: dict[str, Counter[str]] = defaultdict(Counter)
    by_phase: dict[str, Counter[str]] = defaultdict(Counter)
    examples: list[dict[str, Any]] = []
    simulator_anomalies: list[dict[str, Any]] = []

    for episode_index, record in enumerate(records):
        episode_id = str(record["id"])
        task_id, variation_text = episode_id.split("_", 1)
        task_name = id_to_taskname[task_id]
        variation = int(variation_text)
        task_counter = by_task[task_name]
        counters["episodes"] += 1
        task_counter["episodes"] += 1
        try:
            env.load(
                task_name,
                variation,
                simplificationStr="easy",
                generateGoldPath=False,
            )
            env.reset()
        except Exception as exc:  # noqa: BLE001
            counters["episode_load_errors"] += 1
            task_counter["episode_load_errors"] += 1
            _add_example(
                examples,
                max_example_errors,
                episode_id=episode_id,
                task_name=task_name,
                issue="episode_load_error",
                detail=str(exc),
            )
            continue

        history: list[dict[str, str]] = []
        for message in record.get("conversations", []):
            role = _role(message)
            content = str(message.get("value", message.get("content", ""))).strip()
            if role != "assistant":
                history.append({"role": role, "content": content})
                continue
            command = _extract_action(content)
            if command is None:
                history.append({"role": role, "content": content})
                continue

            counters["steps"] += 1
            task_counter["steps"] += 1
            public_commands = public_environment_commands(env)
            if public_commands is None:
                counters["public_api_missing"] += 1
                task_counter["public_api_missing"] += 1
                public_commands = ()
            normalized_inventory = {_normalize(item): item for item in public_commands}
            command_in_inventory = _normalize(command) in normalized_inventory
            if command_in_inventory:
                counters["command_inventory_hits"] += 1
                task_counter["command_inventory_hits"] += 1

            expected_phase = None
            phase_parse_error = None
            try:
                expected_phase = infer_dmpo_macro_action(
                    "scienceworld_phase",
                    command,
                    history=history,
                )
            except ValueError as exc:
                phase_parse_error = str(exc)
                counters["expert_phase_parse_errors"] += 1
                task_counter["expert_phase_parse_errors"] += 1

            grouped = commands_by_macro_action(
                "scienceworld_phase",
                public_commands,
                history=history,
            )
            phase_mask_hit = expected_phase is not None and expected_phase in grouped
            phase_exact_hit = (
                expected_phase is not None
                and _normalize(command)
                in {_normalize(item) for item in grouped.get(expected_phase, ())}
            )
            if phase_mask_hit:
                counters["phase_mask_hits"] += 1
                task_counter["phase_mask_hits"] += 1
            if phase_exact_hit:
                counters["phase_exact_hits"] += 1
                task_counter["phase_exact_hits"] += 1
            if expected_phase is not None:
                phase_counter = by_phase[expected_phase.value]
                phase_counter["steps"] += 1
                phase_counter["command_inventory_hits"] += int(command_in_inventory)
                phase_counter["phase_mask_hits"] += int(phase_mask_hit)
                phase_counter["phase_exact_hits"] += int(phase_exact_hit)

            try:
                observation, _, _, _ = env.step(command)
                lowered_observation = str(observation).lower()
                simulator_invalid = any(
                    pattern in lowered_observation for pattern in _INVALID_PATTERNS
                )
                simulator_ambiguous = "ambiguous request" in lowered_observation
            except Exception as exc:  # noqa: BLE001
                observation = f"step exception: {exc}"
                simulator_invalid = True
                simulator_ambiguous = False
                counters["simulator_step_exceptions"] += 1
                task_counter["simulator_step_exceptions"] += 1
            counters["simulator_invalid_actions"] += int(simulator_invalid)
            task_counter["simulator_invalid_actions"] += int(simulator_invalid)
            counters["simulator_ambiguous_actions"] += int(simulator_ambiguous)
            task_counter["simulator_ambiguous_actions"] += int(simulator_ambiguous)

            if not (command_in_inventory and phase_mask_hit and phase_exact_hit) or simulator_invalid:
                example = dict(
                    episode_id=episode_id,
                    task_name=task_name,
                    step=task_counter["steps"],
                    command=command,
                    expected_phase=(expected_phase.value if expected_phase else None),
                    phase_parse_error=phase_parse_error,
                    command_in_inventory=command_in_inventory,
                    phase_mask_hit=phase_mask_hit,
                    phase_exact_hit=phase_exact_hit,
                    simulator_invalid=simulator_invalid,
                    simulator_ambiguous=simulator_ambiguous,
                    observation=str(observation)[:500],
                    public_command_count=len(public_commands),
                )
                _add_example(examples, max_example_errors, **example)
                if simulator_invalid or simulator_ambiguous:
                    _add_example(simulator_anomalies, max_example_errors, **example)
            history.append({"role": role, "content": content})

    return {
        "scope": {
            "episodes": counters["episodes"],
            "task_families": len(by_task),
            "steps": counters["steps"],
            "generate_gold_path": False,
            "simplification": "easy",
        },
        "summary": _summary(counters),
        "by_phase": {
            name: _summary(values) for name, values in sorted(by_phase.items())
        },
        "by_task": {
            name: _summary(values) for name, values in sorted(by_task.items())
        },
        "examples": examples,
        "simulator_anomalies": simulator_anomalies,
    }


def _summary(values: Counter[str]) -> dict[str, Any]:
    steps = values["steps"]
    result = dict(values)
    for numerator, output_name in (
        ("command_inventory_hits", "command_inventory_coverage"),
        ("phase_mask_hits", "phase_mask_coverage"),
        ("phase_exact_hits", "phase_exact_coverage"),
        ("simulator_invalid_actions", "simulator_invalid_rate"),
        ("simulator_ambiguous_actions", "simulator_ambiguous_rate"),
    ):
        result[output_name] = values[numerator] / steps if steps else 0.0
    return result


def _extract_action(content: str) -> str | None:
    match = _ACTION_RE.search(content)
    if match is None:
        return None
    return next(
        (line.strip() for line in match.group("action").splitlines() if line.strip()),
        None,
    )


def _role(message: dict[str, Any]) -> str:
    role = str(message.get("from", message.get("role", ""))).lower()
    return "assistant" if role in {"assistant", "gpt"} else "user"


def _normalize(command: str) -> str:
    return re.sub(r"\s+", " ", str(command).strip().lower())


def _add_example(
    examples: list[dict[str, Any]],
    limit: int,
    **record: Any,
) -> None:
    if len(examples) < limit:
        examples.append(record)


if __name__ == "__main__":
    main()
