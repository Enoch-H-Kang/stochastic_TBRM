"""Merge expert data with audited, train-only outcome rollouts.

Each rollout bundle is a directory produced by an online evaluator and must
contain ``summary.json``, ``episodes.jsonl``, and ``trajectories.jsonl``.  The
companion files make the split and scalar environment rewards independently
checkable before any trajectory is admitted to the offline replay.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable

from .action_schema import UNIVERSAL_ACTION_ORDER, benchmark_valid_actions
from .offline_data import (
    load_trajectory_jsonl,
    summarize_trajectories,
    write_trajectory_jsonl,
)
from .stochastic_tbrm import TrajectoryExample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, choices=("scienceworld", "alfworld"))
    parser.add_argument("--expert-trajectories", required=True)
    parser.add_argument(
        "--rollout-dir",
        required=True,
        action="append",
        help=(
            "Rollout bundle directory containing summary.json, episodes.jsonl, "
            "and trajectories.jsonl. Repeat for seeds or shards."
        ),
    )
    parser.add_argument("--dmpo-root", default="benchmark_deps/DMPO")
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--report-file")
    parser.add_argument(
        "--drop-heldout-overlap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop authoritative dev/test overlaps; otherwise fail on any overlap.",
    )
    parser.add_argument(
        "--allow-single-outcome",
        action="store_true",
        help="Diagnostic only: permit a merged replay whose scalar labels have no variation.",
    )
    return parser.parse_args()


def _benchmark_kind(name: str) -> str:
    normalized = re.sub(r"[^a-z]", "", str(name).lower())
    if "scienceworld" in normalized or "sciworld" in normalized:
        return "scienceworld"
    if "alfworld" in normalized:
        return "alfworld"
    raise ValueError(f"Unsupported benchmark name: {name!r}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line_number}")
            records.append(value)
    return records


def _scienceworld_split_catalog(dmpo_root: Path) -> dict[str, set[str]]:
    data_root = dmpo_root / "eval_agent/data/sciworld"
    name_to_id = _load_json(data_root / "taskname2id.json")
    result: dict[str, set[str]] = {}
    for split in ("train", "dev", "test"):
        entries = _load_json(data_root / f"{split}_indices.json")
        result[split] = {f"{name_to_id[name]}_{variation}" for name, variation in entries}
    return result


def _alfworld_split_for_game_file(game_file: str) -> str | None:
    normalized = str(game_file).replace("\\", "/")
    match = re.search(r"(?:^|/)json_2\.1\.1/(train|valid_seen|valid_unseen)(?:/|$)", normalized)
    if match is None:
        return None
    return {
        "train": "train",
        "valid_seen": "dev",
        "valid_unseen": "test",
    }[match.group(1)]


def _alfworld_expert_catalog(dmpo_root: Path) -> tuple[set[str], set[str]]:
    records = _load_json(dmpo_root / "data/alfworld_sft.json")
    train_ids: set[str] = set()
    for record in records:
        game_file = str(record.get("game_file", ""))
        if _alfworld_split_for_game_file(game_file) != "train":
            raise ValueError(f"ALFWorld SFT record is not from train: {game_file!r}")
        train_ids.add(Path(game_file).name)

    heldout_ids: set[str] = set()
    games_root = dmpo_root / "eval_agent/data/alfworld/json_2.1.1"
    for dirname in ("valid_seen", "valid_unseen"):
        heldout_ids.update(path.parent.name for path in (games_root / dirname).rglob("game.tw-pddl"))
    return train_ids, heldout_ids


def _trajectory_game_file(trajectory: TrajectoryExample) -> str | None:
    values = {
        str(
            transition.metadata.get("task_game_file")
            or transition.metadata.get("source_game_file")
        )
        for transition in trajectory.transitions
        if transition.metadata.get("task_game_file")
        or transition.metadata.get("source_game_file")
    }
    if len(values) > 1:
        raise ValueError(f"Trajectory {trajectory.episode_id} contains multiple ALFWorld game files")
    return next(iter(values), None)


def _trajectory_action_schema(trajectory: TrajectoryExample) -> tuple[str, ...]:
    """Return the ordered macro vocabulary that gives action IDs their meaning."""

    return tuple(action.value for action in benchmark_valid_actions(trajectory.benchmark_name))


def _validate_trajectory_shape(
    trajectory: TrajectoryExample,
    benchmark: str,
    *,
    collected_online: bool = False,
) -> None:
    if _benchmark_kind(trajectory.benchmark_name) != benchmark:
        raise ValueError(
            f"Trajectory {trajectory.episode_id} benchmark {trajectory.benchmark_name!r} "
            f"does not match {benchmark}"
        )
    if not trajectory.transitions:
        raise ValueError(f"Trajectory {trajectory.episode_id} has no transitions")
    if not math.isfinite(trajectory.trajectory_label) or not math.isfinite(trajectory.total_reward):
        raise ValueError(f"Trajectory {trajectory.episode_id} has a non-finite scalar outcome")
    if not math.isclose(
        trajectory.trajectory_label,
        trajectory.total_reward,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise ValueError(f"Trajectory {trajectory.episode_id} does not preserve total reward as its label")
    allowed_action_ids = {
        UNIVERSAL_ACTION_ORDER.index(action) for action in benchmark_valid_actions(trajectory.benchmark_name)
    }
    for index, transition in enumerate(trajectory.transitions):
        if transition.task_id != trajectory.task_id:
            raise ValueError(f"Trajectory {trajectory.episode_id} has inconsistent task IDs")
        if transition.turn_index != index:
            raise ValueError(f"Trajectory {trajectory.episode_id} has non-contiguous turn indices")
        if transition.action_id not in transition.valid_action_ids:
            raise ValueError(f"Trajectory {trajectory.episode_id} executed a masked action")
        if transition.action_id not in allowed_action_ids:
            raise ValueError(f"Trajectory {trajectory.episode_id} contains an out-of-schema action")
        if transition.done != (index == len(trajectory.transitions) - 1):
            raise ValueError(f"Trajectory {trajectory.episode_id} has an invalid terminal marker")
    terminal = trajectory.transitions[-1]
    # Legacy expert preparation kept the benchmark-wide mask on terminal next
    # states. Newly collected online data must use an empty terminal mask.
    if collected_online and terminal.next_valid_action_ids:
        raise ValueError(f"Trajectory {trajectory.episode_id} terminal state has valid actions")
    if not math.isclose(
        terminal.reward,
        trajectory.trajectory_label,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise ValueError(f"Trajectory {trajectory.episode_id} terminal reward differs from scalar label")


def _validate_bundle(
    bundle_dir: Path,
    *,
    benchmark: str,
) -> tuple[list[TrajectoryExample], dict[str, Any]]:
    summary_path = bundle_dir / "summary.json"
    episodes_path = bundle_dir / "episodes.jsonl"
    trajectories_path = bundle_dir / "trajectories.jsonl"
    for path in (summary_path, episodes_path, trajectories_path):
        if not path.is_file():
            raise FileNotFoundError(f"Rollout bundle is missing {path}")

    summary = _load_json(summary_path)
    if str(summary.get("split", "")).lower() != "train":
        raise ValueError(f"Rollout bundle {bundle_dir} is not marked split=train")
    if _benchmark_kind(str(summary.get("benchmark", ""))) != benchmark:
        raise ValueError(f"Rollout bundle {bundle_dir} has the wrong benchmark")
    generator_endpoint = summary.get("generator_endpoint")
    if not isinstance(generator_endpoint, dict):
        raise ValueError(f"Rollout bundle {bundle_dir} lacks generator endpoint provenance")
    if (
        not generator_endpoint.get("id")
        or not generator_endpoint.get("revision")
        or not generator_endpoint.get("dtype")
        or not generator_endpoint.get("max_model_len")
    ):
        raise ValueError(f"Rollout bundle {bundle_dir} lacks pinned generator identity")
    if generator_endpoint.get("adapter_sha256") is not None:
        raise ValueError(f"Rollout bundle {bundle_dir} must use the unmodified base generator")

    episodes = _load_jsonl_records(episodes_path)
    trajectories = load_trajectory_jsonl(trajectories_path)
    expected = int(summary.get("episodes_completed", -1))
    if expected != len(episodes) or expected != len(trajectories):
        raise ValueError(
            f"Bundle {bundle_dir} count mismatch: summary={expected}, "
            f"episodes={len(episodes)}, trajectories={len(trajectories)}"
        )

    for index, (episode, trajectory) in enumerate(zip(episodes, trajectories, strict=True)):
        _validate_trajectory_shape(trajectory, benchmark, collected_online=True)
        if str(episode.get("split", "")).lower() != "train":
            raise ValueError(f"Bundle {bundle_dir} episode {index} is not marked train")
        if str(episode.get("task_id")) != str(trajectory.task_id):
            raise ValueError(f"Bundle {bundle_dir} episode/trajectory task mismatch at {index}")
        reward = 0.0 if episode.get("reward") is None else float(episode["reward"])
        if not math.isclose(reward, trajectory.trajectory_label, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"Bundle {bundle_dir} scalar reward mismatch at episode {index}")
        if bool(episode.get("success")) != trajectory.success:
            raise ValueError(f"Bundle {bundle_dir} success mismatch at episode {index}")

    return trajectories, {
        "directory": str(bundle_dir),
        "summary_sha256": _sha256(summary_path),
        "episodes_sha256": _sha256(episodes_path),
        "trajectories_sha256": _sha256(trajectories_path),
        "episodes": len(trajectories),
        "seed": summary.get("seed"),
        "policy": summary.get("policy"),
        "generator_endpoint": generator_endpoint,
    }


def _with_rollout_identity(
    trajectory: TrajectoryExample,
    *,
    bundle_name: str,
    index: int,
) -> TrajectoryExample:
    safe_bundle = re.sub(r"[^a-zA-Z0-9_.-]+", "-", bundle_name).strip("-") or "bundle"
    episode_id = f"{_benchmark_kind(trajectory.benchmark_name)}-rollout-{safe_bundle}-{index:05d}"
    transitions = tuple(
        replace(
            transition,
            episode_id=episode_id,
            metadata={
                **transition.metadata,
                "replay_source": "train_online_rollout",
                "rollout_bundle": safe_bundle,
                "original_episode_id": trajectory.episode_id,
            },
        )
        for transition in trajectory.transitions
    )
    return replace(trajectory, episode_id=episode_id, transitions=transitions)


def _label_report(trajectories: Iterable[TrajectoryExample]) -> dict[str, Any]:
    items = list(trajectories)
    labels = [float(item.trajectory_label) for item in items]
    counts = Counter(format(label, ".12g") for label in labels)
    return {
        "trajectories": len(items),
        "minimum": min(labels) if labels else None,
        "maximum": max(labels) if labels else None,
        "mean": sum(labels) / len(labels) if labels else None,
        "unique": len(counts),
        "histogram": dict(sorted(counts.items(), key=lambda pair: float(pair[0]))),
        "successes": sum(item.success for item in items),
        "failures": sum(not item.success for item in items),
    }


def prepare_replay(
    *,
    benchmark: str,
    expert_path: Path,
    rollout_dirs: list[Path],
    dmpo_root: Path,
    output_path: Path,
    report_path: Path,
    drop_heldout_overlap: bool = True,
    require_outcome_diversity: bool = True,
) -> dict[str, Any]:
    benchmark = _benchmark_kind(benchmark)
    resolved_output = output_path.resolve()
    if resolved_output == expert_path.resolve():
        raise ValueError("Output replay must not overwrite the expert input")
    for rollout_dir in rollout_dirs:
        if resolved_output == (rollout_dir / "trajectories.jsonl").resolve():
            raise ValueError("Output replay must not overwrite a rollout input")
    if report_path.resolve() == resolved_output:
        raise ValueError("Report path must differ from the output replay path")

    expert_trajectories = load_trajectory_jsonl(expert_path)
    if not expert_trajectories:
        raise ValueError("Expert replay is empty")
    for trajectory in expert_trajectories:
        _validate_trajectory_shape(trajectory, benchmark)
    expert_schemas = {_trajectory_action_schema(trajectory) for trajectory in expert_trajectories}
    if len(expert_schemas) != 1:
        raise ValueError("Expert replay mixes incompatible macro-action schemas")
    expert_schema = next(iter(expert_schemas))

    if benchmark == "scienceworld":
        catalog = _scienceworld_split_catalog(dmpo_root)
        heldout_ids = catalog["dev"] | catalog["test"]
        allowed_expert_ids = catalog["train"] - heldout_ids
    else:
        allowed_expert_ids, heldout_ids = _alfworld_expert_catalog(dmpo_root)

    kept_experts: list[TrajectoryExample] = []
    excluded_experts: list[str] = []
    for trajectory in expert_trajectories:
        task_id = str(trajectory.task_id)
        if benchmark == "alfworld":
            game_file = _trajectory_game_file(trajectory)
            is_allowed = (
                game_file is not None
                and _alfworld_split_for_game_file(game_file) == "train"
                and Path(game_file).name in allowed_expert_ids
            )
        else:
            is_allowed = task_id in allowed_expert_ids and task_id not in heldout_ids
        if not is_allowed:
            excluded_experts.append(task_id)
        else:
            kept_experts.append(trajectory)
    if excluded_experts and not drop_heldout_overlap:
        raise ValueError(f"Expert replay contains held-out/unknown tasks: {excluded_experts[:10]}")

    kept_rollouts: list[TrajectoryExample] = []
    excluded_rollouts: list[str] = []
    bundle_reports: list[dict[str, Any]] = []
    seen_bundle_names: set[str] = set()
    expected_generator_identity: dict[str, Any] | None = None
    for bundle_dir in sorted(rollout_dirs, key=lambda path: str(path)):
        if bundle_dir.name in seen_bundle_names:
            raise ValueError(f"Rollout bundle directory names must be unique: {bundle_dir.name}")
        seen_bundle_names.add(bundle_dir.name)
        trajectories, bundle_report = _validate_bundle(bundle_dir, benchmark=benchmark)
        generator = bundle_report["generator_endpoint"]
        stable_generator_identity = {
            field: generator.get(field)
            for field in ("id", "revision", "dtype", "max_model_len", "batching")
        }
        if expected_generator_identity is None:
            expected_generator_identity = stable_generator_identity
        elif stable_generator_identity != expected_generator_identity:
            raise ValueError("Rollout bundles use different base-generator identities/settings")
        incompatible_schemas = {
            _trajectory_action_schema(trajectory)
            for trajectory in trajectories
            if _trajectory_action_schema(trajectory) != expert_schema
        }
        if incompatible_schemas:
            raise ValueError(
                f"Rollout bundle {bundle_dir} uses a macro-action schema that does not "
                "match the expert replay"
            )
        bundle_report["action_schema"] = list(expert_schema)
        bundle_reports.append(bundle_report)
        for index, trajectory in enumerate(trajectories):
            task_id = str(trajectory.task_id)
            is_train = task_id in allowed_expert_ids if benchmark == "scienceworld" else False
            if benchmark == "alfworld":
                game_file = _trajectory_game_file(trajectory)
                if game_file is None:
                    raise ValueError(
                        f"ALFWorld rollout {trajectory.episode_id} lacks task_game_file provenance"
                    )
                is_train = _alfworld_split_for_game_file(game_file) == "train"
            split_markers = {
                transition.metadata.get("source_split")
                for transition in trajectory.transitions
                if transition.metadata.get("source_split") is not None
            }
            if split_markers and split_markers != {"train"}:
                is_train = False
            if not is_train:
                excluded_rollouts.append(task_id)
                continue
            kept_rollouts.append(
                _with_rollout_identity(trajectory, bundle_name=bundle_dir.name, index=index)
            )
    if excluded_rollouts and not drop_heldout_overlap:
        raise ValueError(f"Rollout replay contains held-out/unknown tasks: {excluded_rollouts[:10]}")

    merged = [*kept_experts, *kept_rollouts]
    episode_ids = [trajectory.episode_id for trajectory in merged]
    duplicates = [key for key, count in Counter(episode_ids).items() if count > 1]
    if duplicates:
        raise ValueError(f"Merged replay contains duplicate episode IDs: {duplicates[:10]}")
    outcome_report = _label_report(merged)
    if require_outcome_diversity and outcome_report["unique"] < 2:
        raise ValueError(
            "Merged replay has only one scalar outcome. Collect failed/suboptimal train rollouts "
            "or use --allow-single-outcome for a diagnostic-only build."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.tmp")
    write_trajectory_jsonl(temporary_path, merged)
    temporary_path.replace(output_path)
    report = {
        "schema_version": 1,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "benchmark": benchmark,
        "action_schema": list(expert_schema),
        "split_policy": "train minus authoritative dev/test overlap",
        "expert_input": {
            "path": str(expert_path),
            "sha256": _sha256(expert_path),
            "input_trajectories": len(expert_trajectories),
            "kept_trajectories": len(kept_experts),
            "excluded_heldout_or_unknown": len(excluded_experts),
            "excluded_task_ids": sorted(set(excluded_experts)),
        },
        "rollout_inputs": bundle_reports,
        "rollouts": {
            "kept_trajectories": len(kept_rollouts),
            "excluded_heldout_or_unknown": len(excluded_rollouts),
            "excluded_task_ids": sorted(set(excluded_rollouts)),
        },
        "outcomes": outcome_report,
        "merged_summary": summarize_trajectories(merged),
        "output": {
            "path": str(output_path),
            "sha256": _sha256(output_path),
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_report_path = report_path.with_name(f".{report_path.name}.tmp")
    with temporary_report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary_report_path.replace(report_path)
    return report


def main() -> None:
    args = parse_args()
    output_path = Path(args.output_file).expanduser().resolve()
    report_path = (
        Path(args.report_file).expanduser().resolve()
        if args.report_file
        else output_path.with_suffix(output_path.suffix + ".report.json")
    )
    report = prepare_replay(
        benchmark=args.benchmark,
        expert_path=Path(args.expert_trajectories).expanduser().resolve(),
        rollout_dirs=[Path(path).expanduser().resolve() for path in args.rollout_dir],
        dmpo_root=Path(args.dmpo_root).expanduser().resolve(),
        output_path=output_path,
        report_path=report_path,
        drop_heldout_overlap=args.drop_heldout_overlap,
        require_outcome_diversity=not args.allow_single_outcome,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
