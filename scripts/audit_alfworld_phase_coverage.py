#!/usr/bin/env python3
"""Audit ALFWorldPhase expert-action realization using CPU-only helpers."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from typing import Any

from tbrm_alignment.action_schema import benchmark_valid_actions
from tbrm_alignment.dmpo_adapter import (
    _extract_react_action,
    _message_role,
    infer_dmpo_macro_action,
)
import tbrm_alignment.dmpo_state_features as state_features
from tbrm_alignment.dmpo_state_features import (
    canonical_dmpo_history,
    structured_dmpo_command_candidates,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def _family(record: dict[str, Any]) -> str:
    game_file = str(record.get("game_file", "unknown"))
    return Path(game_file).parent.name.split("-", 1)[0]


def _normalized_command(command: str) -> str:
    return re.sub(r"\s+", " ", command.strip().lower())


def _counter_dict(value: Counter[str]) -> dict[str, int]:
    return dict(sorted(value.items()))


def main() -> None:
    args = parse_args()
    records = json.loads(Path(args.data).read_text(encoding="utf-8"))
    phases = benchmark_valid_actions("ALFWorldPhase")
    overall: Counter[str] = Counter()
    by_phase: defaultdict[str, Counter[str]] = defaultdict(Counter)
    by_task_type: defaultdict[str, Counter[str]] = defaultdict(Counter)
    phase_by_task_type: defaultdict[str, Counter[str]] = defaultdict(Counter)
    failures: list[dict[str, Any]] = []
    compute_alf_memory = state_features._alf_memory

    try:
        for record in records:
            task_type = _family(record)
            history: list[dict[str, str]] = []
            for message in record["conversations"]:
                role = _message_role(message)
                content = str(message.get("value", message.get("content", ""))).strip()
                if role == "user":
                    history.append({"role": role, "content": content})
                    continue
                if role != "assistant":
                    continue
                expert_command = _extract_react_action(content)
                if expert_command is None:
                    history.append({"role": role, "content": content})
                    continue

                memory = compute_alf_memory(canonical_dmpo_history(history))
                # Candidate generation and phase inference repeatedly derive the
                # same immutable state facts. Reuse them to keep the full audit
                # linear in expert steps; this changes no candidate semantics.
                state_features._alf_memory = lambda _history, value=memory: value
                expert_base = infer_dmpo_macro_action(
                    "alfworld", expert_command, history=history
                )
                expert_phase = infer_dmpo_macro_action(
                    "alfworld_phase", expert_command, history=history
                )
                candidates_by_phase = {
                    phase: structured_dmpo_command_candidates(
                        "ALFWorldPhase", phase, history, limit=256
                    )
                    for phase in phases
                }
                selected_candidates = candidates_by_phase[expert_phase]
                candidate_bases = []
                for candidate in selected_candidates:
                    try:
                        candidate_bases.append(
                            infer_dmpo_macro_action(
                                "alfworld", candidate, history=history
                            )
                        )
                    except ValueError:
                        overall["candidate_parse_errors"] += 1

                metrics = {
                    "steps": True,
                    "selected_phase_available": bool(selected_candidates),
                    "selected_phase_empty": not selected_candidates,
                    "candidate_same_base": expert_base in candidate_bases,
                    "candidate_exact": _normalized_command(expert_command)
                    in {_normalized_command(item) for item in selected_candidates},
                    "target_type_unknown": memory.target_type is None,
                    "destination_type_unknown": memory.destination_type is None,
                    "target_object_unknown": memory.target_object is None,
                    "destination_object_unknown": memory.destination_object is None,
                }
                for key, enabled in metrics.items():
                    if enabled:
                        overall[key] += 1
                        by_phase[expert_phase.value][key] += 1
                        by_task_type[task_type][key] += 1
                phase_by_task_type[task_type][expert_phase.value] += 1
                for phase, candidates in candidates_by_phase.items():
                    if not candidates:
                        key = f"empty_phase.{phase.value}"
                        overall[key] += 1
                        by_task_type[task_type][key] += 1

                if not metrics["candidate_same_base"] and len(failures) < 100:
                    failures.append(
                        {
                            "task_type": task_type,
                            "expert_command": expert_command,
                            "expert_base": expert_base.value,
                            "expert_phase": expert_phase.value,
                            "phase_candidates": list(selected_candidates),
                            "task": memory.task,
                            "current_location": memory.current_location,
                            "held_object": memory.held_object,
                            "target_object": memory.target_object,
                            "destination_object": memory.destination_object,
                        }
                    )
                history.append({"role": role, "content": content})
    finally:
        state_features._alf_memory = compute_alf_memory

    output = {
        "data": str(Path(args.data).resolve()),
        "records": len(records),
        "overall": _counter_dict(overall),
        "by_phase": {
            key: _counter_dict(value) for key, value in sorted(by_phase.items())
        },
        "by_task_type": {
            key: _counter_dict(value) for key, value in sorted(by_task_type.items())
        },
        "phase_by_task_type": {
            key: _counter_dict(value)
            for key, value in sorted(phase_by_task_type.items())
        },
        "sample_same_base_failures": failures,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(output["overall"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
