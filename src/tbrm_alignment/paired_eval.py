"""Validation helpers for matched, publishable agent evaluations."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
from datetime import datetime, timezone
from typing import Any


MATCHED_CONTRACT_FIELDS = (
    "environment_benchmark",
    "action_schema",
    "split",
    "episode_start",
    "episodes_requested",
    "seed",
    "generator_model",
    "max_new_tokens",
    "generation_temperature",
    "top_p",
    "do_sample",
    "environment_valid_action_constraint",
    "environment_command_limit",
    "action_interface",
)

_SHARD_INVARIANT_CONTRACT_FIELDS = tuple(
    field
    for field in MATCHED_CONTRACT_FIELDS
    if field not in {"episode_start", "episodes_requested"}
)
_SHARD_INVARIANT_ENDPOINT_FIELDS = (
    "id",
    "revision",
    "dtype",
    "max_model_len",
    "batching",
    "adapter_sha256",
)


def generator_endpoint_identity(
    base_url: str,
    *,
    api_key: str = "EMPTY",
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Read model, revision, and adapter identity published by the local server."""

    import httpx

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    response = httpx.get(
        f"{base_url.rstrip('/')}/models",
        headers=headers,
        timeout=timeout,
    )
    response.raise_for_status()
    records = response.json().get("data", [])
    if len(records) != 1 or not isinstance(records[0], dict):
        raise ValueError("Generator endpoint must publish exactly one model identity")
    return dict(records[0])


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object in {path}")
    return value


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            records.append(value)
    return records


def validate_eval_bundle(bundle_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    summary_path = bundle_dir / "summary.json"
    episodes_path = bundle_dir / "episodes.jsonl"
    if not summary_path.is_file() or not episodes_path.is_file():
        raise FileNotFoundError(f"Incomplete evaluation bundle: {bundle_dir}")
    summary = _load_json(summary_path)
    episodes = _load_jsonl(episodes_path)
    contract = summary.get("evaluation_contract")
    if not isinstance(contract, dict):
        raise ValueError(f"Evaluation bundle lacks evaluation_contract: {bundle_dir}")
    completed = int(contract.get("episodes_completed", -1))
    requested = int(contract.get("episodes_requested", -1))
    if completed != requested or completed != len(episodes):
        raise ValueError(
            f"Evaluation bundle is incomplete: requested={requested}, "
            f"completed={completed}, records={len(episodes)}"
        )
    split = str(contract.get("split", ""))
    seed = contract.get("seed")
    for index, episode in enumerate(episodes):
        if str(episode.get("split", "")) != split:
            raise ValueError(f"Episode {index} split differs from its evaluation contract")
        if episode.get("reward") is not None and not math.isfinite(float(episode["reward"])):
            raise ValueError(f"Episode {index} has a non-finite reward")
    if seed is None:
        raise ValueError(f"Evaluation bundle has no seed: {bundle_dir}")
    return summary, episodes


def validate_paired_eval(
    tbrm_dir: Path,
    baseline_dir: Path,
    *,
    require_test: bool = True,
) -> dict[str, Any]:
    tbrm_summary, tbrm_episodes = validate_eval_bundle(tbrm_dir)
    baseline_summary, baseline_episodes = validate_eval_bundle(baseline_dir)
    left = tbrm_summary["evaluation_contract"]
    right = baseline_summary["evaluation_contract"]
    mismatches = {
        field: {"tbrm": left.get(field), "baseline": right.get(field)}
        for field in MATCHED_CONTRACT_FIELDS
        if left.get(field) != right.get(field)
    }
    if mismatches:
        raise ValueError(f"Paired evaluation contract mismatch: {mismatches}")
    if require_test and left.get("split") != "test":
        raise ValueError("Publishable paired evaluation must use split=test")
    tbrm_tasks = [_episode_task_key(record) for record in tbrm_episodes]
    baseline_tasks = [_episode_task_key(record) for record in baseline_episodes]
    if tbrm_tasks != baseline_tasks:
        raise ValueError("Paired evaluations do not contain the same ordered tasks")
    tbrm_generator = tbrm_summary.get("generator_endpoint")
    baseline_generator = baseline_summary.get("generator_endpoint")
    if not isinstance(tbrm_generator, dict) or not isinstance(baseline_generator, dict):
        raise ValueError("Paired evaluations lack generator endpoint identity")
    for field in ("id", "revision", "dtype", "max_model_len"):
        if tbrm_generator.get(field) is None or baseline_generator.get(field) is None:
            raise ValueError(f"Paired evaluations lack generator {field}")
        if tbrm_generator.get(field) != baseline_generator.get(field):
            raise ValueError(f"Paired evaluations use different generator {field}")
    if tbrm_generator.get("batching") != baseline_generator.get("batching"):
        raise ValueError("Paired evaluations use different generator batching settings")
    if tbrm_generator.get("adapter_sha256") is not None:
        raise ValueError("TBRM evaluation must use the unmodified base generator")
    if not baseline_generator.get("adapter_sha256"):
        raise ValueError("DMPO baseline evaluation must use its generator adapter")
    reward_differences = [
        float(left_record.get("reward") or 0.0)
        - float(right_record.get("reward") or 0.0)
        for left_record, right_record in zip(
            tbrm_episodes, baseline_episodes, strict=True
        )
    ]
    success_differences = [
        float(bool(left_record.get("success")))
        - float(bool(right_record.get("success")))
        for left_record, right_record in zip(
            tbrm_episodes, baseline_episodes, strict=True
        )
    ]
    return {
        "matched_contract": {field: left.get(field) for field in MATCHED_CONTRACT_FIELDS},
        "episodes": len(tbrm_tasks),
        "task_ids_match": True,
        "tbrm_generator": tbrm_generator,
        "baseline_generator": baseline_generator,
        "tbrm_summary": tbrm_summary.get("summary", {}),
        "baseline_summary": baseline_summary.get("summary", {}),
        "paired_reward_difference": _paired_difference_summary(reward_differences),
        "paired_success_difference": _paired_difference_summary(success_differences),
    }


def merge_eval_shards(
    shard_dirs: list[Path],
    output_dir: Path,
) -> dict[str, Any]:
    """Merge complete contiguous evaluator shards into one validated bundle."""

    if not shard_dirs:
        raise ValueError("At least one evaluation shard is required")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation bundle: {output_dir}")

    loaded = [validate_eval_bundle(path) for path in shard_dirs]
    first_summary = loaded[0][0]
    first_contract = first_summary["evaluation_contract"]
    first_endpoint = first_summary.get("generator_endpoint")
    if not isinstance(first_endpoint, dict):
        raise ValueError(f"Evaluation shard lacks generator endpoint: {shard_dirs[0]}")

    checkpoint_dir = first_summary.get("checkpoint_dir")
    episodes: list[dict[str, Any]] = []
    provenance: list[dict[str, Any]] = []
    for shard_dir, (summary, records) in zip(shard_dirs, loaded, strict=True):
        contract = summary["evaluation_contract"]
        mismatches = {
            field: {"first": first_contract.get(field), "shard": contract.get(field)}
            for field in _SHARD_INVARIANT_CONTRACT_FIELDS
            if first_contract.get(field) != contract.get(field)
        }
        if mismatches:
            raise ValueError(f"Evaluation shard contract mismatch: {mismatches}")
        endpoint = summary.get("generator_endpoint")
        if not isinstance(endpoint, dict):
            raise ValueError(f"Evaluation shard lacks generator endpoint: {shard_dir}")
        endpoint_mismatches = {
            field: {"first": first_endpoint.get(field), "shard": endpoint.get(field)}
            for field in _SHARD_INVARIANT_ENDPOINT_FIELDS
            if first_endpoint.get(field) != endpoint.get(field)
        }
        if endpoint_mismatches:
            raise ValueError(
                f"Evaluation shard generator mismatch: {endpoint_mismatches}"
            )
        if summary.get("checkpoint_dir") != checkpoint_dir:
            raise ValueError("Evaluation shards use different TBRM checkpoints")
        start = int(contract["episode_start"])
        requested = int(contract["episodes_requested"])
        indices = [int(record.get("episode_index", -1)) for record in records]
        if indices != list(range(start, start + requested)):
            raise ValueError(
                f"Evaluation shard indices are not contiguous from {start}: {shard_dir}"
            )
        episodes.extend(records)
        provenance.append(
            {
                "bundle_dir": str(shard_dir.resolve()),
                "episode_start": start,
                "episodes": requested,
                "generator_endpoint": endpoint,
            }
        )

    episodes.sort(key=lambda record: int(record["episode_index"]))
    indices = [int(record["episode_index"]) for record in episodes]
    first_index = indices[0]
    if indices != list(range(first_index, first_index + len(indices))):
        raise ValueError("Evaluation shards overlap or leave gaps")

    merged_contract = dict(first_contract)
    merged_contract.update(
        {
            "episode_start": first_index,
            "episodes_requested": len(episodes),
            "episodes_completed": len(episodes),
        }
    )
    merged_summary = dict(first_summary)
    merged_summary.update(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "episode_start": first_index,
            "episodes_requested": len(episodes),
            "episodes_completed": len(episodes),
            "evaluation_contract": merged_contract,
            "summary": _summarize_episode_records(episodes),
            "merged_shards": provenance,
        }
    )

    output_dir.mkdir(parents=True)
    (output_dir / "episodes.jsonl").write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in episodes),
        encoding="utf-8",
    )
    (output_dir / "summary.json").write_text(
        json.dumps(merged_summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    validate_eval_bundle(output_dir)
    return merged_summary


def _summarize_episode_records(records: list[dict[str, Any]]) -> dict[str, float | int]:
    rewards = [float(record["reward"]) for record in records if record.get("reward") is not None]
    return {
        "episodes": len(records),
        "avg_reward": sum(rewards) / len(rewards) if rewards else 0.0,
        "success_rate": sum(bool(record.get("success")) for record in records) / len(records),
        "avg_steps": sum(float(record.get("steps", 0)) for record in records) / len(records),
    }


def _episode_task_key(record: dict[str, Any]) -> str:
    return str(record.get("task_game_file") or record.get("task_id"))


def _paired_difference_summary(
    differences: list[float],
    *,
    bootstrap_samples: int = 10_000,
    seed: int = 1729,
) -> dict[str, Any]:
    if not differences:
        raise ValueError("Cannot summarize an empty paired evaluation")
    count = len(differences)
    mean = sum(differences) / count
    rng = random.Random(seed)
    bootstrap_means = sorted(
        sum(differences[rng.randrange(count)] for _ in range(count)) / count
        for _ in range(bootstrap_samples)
    )
    lower = bootstrap_means[int(0.025 * bootstrap_samples)]
    upper = bootstrap_means[min(bootstrap_samples - 1, int(0.975 * bootstrap_samples))]
    return {
        "mean": mean,
        "paired_bootstrap_95_ci": [lower, upper],
        "wins": sum(value > 0 for value in differences),
        "ties": sum(value == 0 for value in differences),
        "losses": sum(value < 0 for value in differences),
        "episodes": count,
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": seed,
    }
