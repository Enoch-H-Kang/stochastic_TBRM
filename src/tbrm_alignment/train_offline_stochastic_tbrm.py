"""Train stochastic-TBRM from a static offline trajectory dataset."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

import torch

from .dmpo_adapter import dmpo_config_from_dict, load_dmpo_react_trajectories
from .offline_data import (
    load_trajectory_jsonl,
    summarize_trajectories,
    write_trajectory_jsonl,
)
from .runtime import (
    append_jsonl,
    build_model_from_config,
    build_training_config,
    dump_json,
    load_yaml_config,
    maybe_configure_attention_backend,
    maybe_apply_lora,
    maybe_enable_gradient_checkpointing,
    maybe_freeze_backbone,
    set_global_seed,
)
from .sotopia_pi_adapter import (
    load_sotopia_pi_trajectories,
    sotopia_pi_config_from_dict,
)
from .stochastic_tbrm import (
    StochasticTBRMTrainer,
    TrajectoryExample,
    TrajectoryReplayBuffer,
)
from .action_schema import (
    MacroAction,
    UNIVERSAL_ACTION_ORDER,
    benchmark_action_schema,
    benchmark_valid_actions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument(
        "--output-dir",
        help="Optional override for output.dir in the YAML config.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        help=(
            "Optional stochastic-TBRM checkpoint used to initialize trainable model "
            "weights. Optimizer state and iteration counters restart."
        ),
    )
    parser.add_argument(
        "--skip-warm-start",
        action="store_true",
        help=(
            "Skip configured behavior cloning when resuming from a warm-start "
            "checkpoint. Requires --checkpoint-dir."
        ),
    )
    parser.add_argument(
        "--resume-training-state",
        action="store_true",
        help=(
            "Restore optimizer, iteration, and RNG state from trainer_state.pt in "
            "--checkpoint-dir. This also skips behavior cloning."
        ),
    )
    parser.add_argument(
        "--force-rebuild-dataset",
        action="store_true",
        help="Ignore dataset.prepared_file if it already exists.",
    )
    return parser.parse_args()


def load_offline_trajectories(
    dataset_cfg: dict[str, Any],
    *,
    force_rebuild: bool = False,
):
    dataset_name = str(dataset_cfg.get("name", "sotopia_pi")).strip().lower()
    prepared_file = dataset_cfg.get("prepared_file")
    prepared_path = Path(prepared_file).expanduser() if prepared_file else None
    if prepared_path is not None and prepared_path.exists() and not force_rebuild:
        trajectories = load_trajectory_jsonl(prepared_path)
        source = str(prepared_path)
    elif dataset_name in {"sotopia_pi", "sotopia-pi", "sotopia"}:
        trajectories = load_sotopia_pi_trajectories(
            sotopia_pi_config_from_dict(dataset_cfg)
        )
        source = str(dataset_cfg.get("data_file") or dataset_cfg.get("repo_id", "cmu-lti/sotopia-pi"))
        if prepared_path is not None:
            write_trajectory_jsonl(prepared_path, trajectories)
    elif dataset_name in {"dmpo", "dmpo_react", "dmpo-react"}:
        trajectories = load_dmpo_react_trajectories(
            dmpo_config_from_dict(dataset_cfg)
        )
        source = str(dataset_cfg.get("data_file"))
        if prepared_path is not None:
            write_trajectory_jsonl(prepared_path, trajectories)
    elif dataset_name in {"prepared_jsonl", "trajectory_jsonl", "jsonl"}:
        data_file = dataset_cfg.get("data_file") or dataset_cfg.get("prepared_file")
        if not data_file:
            raise ValueError(
                f"Offline dataset '{dataset_name}' requires data_file or prepared_file."
            )
        source_path = Path(data_file).expanduser()
        if not source_path.is_file():
            raise FileNotFoundError(f"Offline replay file not found: {source_path}")
        trajectories = load_trajectory_jsonl(source_path)
        source = str(source_path)
    else:
        raise ValueError(f"Unsupported offline dataset '{dataset_name}'.")

    extra_files = dataset_cfg.get("extra_data_files", dataset_cfg.get("extra_prepared_files", []))
    if isinstance(extra_files, (str, Path)):
        extra_files = [extra_files]
    source_items: list[str] = [source]
    for extra_file in extra_files or []:
        extra_path = Path(extra_file).expanduser()
        if not extra_path.is_file():
            raise FileNotFoundError(f"Extra offline replay file not found: {extra_path}")
        extra_trajectories = load_trajectory_jsonl(extra_path)
        trajectories.extend(extra_trajectories)
        source_items.append(str(extra_path))

    return trajectories, source_items if len(source_items) > 1 else source


def build_behavior_cloning_replay_buffer(
    trajectories: list[TrajectoryExample],
    *,
    capacity: int,
    successful_trajectories_only: bool,
) -> tuple[TrajectoryReplayBuffer, list[TrajectoryExample]]:
    """Build imitation replay without discarding failures from TBRM training."""

    selected = trajectories
    if successful_trajectories_only:
        selected = [trajectory for trajectory in trajectories if trajectory.success]
        if not selected:
            raise ValueError(
                "warm_start.successful_trajectories_only requires at least one "
                "successful trajectory."
            )
    replay_buffer = TrajectoryReplayBuffer(capacity=capacity)
    for trajectory in selected:
        replay_buffer.add_trajectory(trajectory)
    return replay_buffer, selected


def validate_offline_dataset_contract(
    trajectories,
    dataset_cfg: dict[str, Any],
) -> None:
    """Fail before model allocation when replay semantics do not match the config."""

    expected_name = dataset_cfg.get("benchmark_name")
    if not expected_name:
        return
    expected_schema = benchmark_action_schema(str(expected_name)).name
    allowed_ids = {
        UNIVERSAL_ACTION_ORDER.index(action)
        for action in benchmark_valid_actions(str(expected_name))
    }
    labels: set[float] = set()
    for trajectory in trajectories:
        actual_schema = benchmark_action_schema(trajectory.benchmark_name).name
        if actual_schema != expected_schema:
            raise ValueError(
                f"Replay trajectory {trajectory.episode_id} uses {trajectory.benchmark_name}, "
                f"but dataset.benchmark_name is {expected_name}."
            )
        if not math.isfinite(trajectory.trajectory_label):
            raise ValueError(f"Replay trajectory {trajectory.episode_id} has a non-finite label.")
        if not math.isclose(
            trajectory.trajectory_label,
            trajectory.total_reward,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                f"Replay trajectory {trajectory.episode_id} label differs from total reward."
            )
        labels.add(float(trajectory.trajectory_label))
        for transition in trajectory.transitions:
            if transition.action_id not in allowed_ids:
                raise ValueError(
                    f"Replay trajectory {trajectory.episode_id} contains action ID "
                    f"{transition.action_id} outside {expected_name}."
                )
    if bool(dataset_cfg.get("require_outcome_diversity", False)) and len(labels) < 2:
        raise ValueError(
            "dataset.require_outcome_diversity=true, but the replay contains fewer "
            "than two distinct scalar outcomes."
        )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_trainer_state(
    trainer: StochasticTBRMTrainer,
    checkpoint_dir: Path,
    *,
    iteration: int,
) -> None:
    payload: dict[str, Any] = {
        "iteration": int(iteration),
        "optimizers": trainer.optimizer_state_dict(),
        "python_random_state": random.getstate(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    torch.save(payload, checkpoint_dir / "trainer_state.pt")


def load_trainer_state(
    trainer: StochasticTBRMTrainer,
    checkpoint_dir: Path,
) -> int:
    state_path = checkpoint_dir / "trainer_state.pt"
    if not state_path.is_file():
        raise FileNotFoundError(f"Trainer state not found: {state_path}")
    payload = torch.load(state_path, map_location="cpu", weights_only=False)
    trainer.load_optimizer_state_dict(payload["optimizers"])
    random.setstate(payload["python_random_state"])
    torch.set_rng_state(payload["torch_rng_state"])
    if torch.cuda.is_available() and "cuda_rng_state_all" in payload:
        torch.cuda.set_rng_state_all(payload["cuda_rng_state_all"])
    return int(payload["iteration"])


def validate_replay_audit_contract(dataset_cfg: dict[str, Any]) -> None:
    """Verify a prepared replay against the train-only merge report beside it."""

    if not bool(dataset_cfg.get("require_replay_audit", False)):
        return
    data_file = dataset_cfg.get("data_file") or dataset_cfg.get("prepared_file")
    if not data_file:
        raise ValueError("Audited replay requires dataset.data_file")
    replay_path = Path(data_file).expanduser()
    configured_report = dataset_cfg.get("replay_audit_report")
    report_path = (
        Path(configured_report).expanduser()
        if configured_report
        else replay_path.with_suffix(replay_path.suffix + ".report.json")
    )
    if not report_path.is_file():
        raise FileNotFoundError(f"Replay audit report not found: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    expected_name = str(dataset_cfg.get("benchmark_name", ""))
    expected_kind = "scienceworld" if "scienceworld" in expected_name.lower() else "alfworld"
    if report.get("benchmark") != expected_kind:
        raise ValueError("Replay audit benchmark differs from dataset.benchmark_name")
    if report.get("split_policy") != "train minus authoritative dev/test overlap":
        raise ValueError("Replay audit does not enforce the authoritative train-only policy")
    if report.get("output", {}).get("sha256") != _file_sha256(replay_path):
        raise ValueError("Replay file hash differs from its audit report")
    expected_actions = [action.value for action in benchmark_valid_actions(expected_name)]
    if report.get("action_schema") != expected_actions:
        raise ValueError("Replay audit action schema differs from dataset.benchmark_name")
    if int(report.get("outcomes", {}).get("unique", 0)) < 2:
        raise ValueError("Replay audit does not contain outcome diversity")
    if int(report.get("rollouts", {}).get("kept_trajectories", 0)) < 1:
        raise ValueError("Replay audit contains no accepted train rollouts")


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    if args.resume_training_state and args.checkpoint_dir is None:
        raise ValueError("--resume-training-state requires --checkpoint-dir")
    if args.resume_training_state:
        args.skip_warm_start = True
    if args.skip_warm_start:
        if args.checkpoint_dir is None:
            raise ValueError("--skip-warm-start requires --checkpoint-dir")
        config.setdefault("warm_start", {})["steps"] = 0
    maybe_configure_attention_backend(config)

    if args.output_dir:
        config.setdefault("output", {})["dir"] = args.output_dir

    output_cfg = config.setdefault("output", {})
    output_dir = Path(output_cfg.get("dir", "runs/offline_stochastic_tbrm"))
    checkpoints_dir = output_dir / "checkpoints"

    training_cfg = build_training_config(config)
    set_global_seed(config.get("training", {}).get("seed"))

    dataset_cfg = dict(config.get("dataset", {}))
    trajectories, dataset_source = load_offline_trajectories(
        dataset_cfg,
        force_rebuild=(
            args.force_rebuild_dataset
            or bool(dataset_cfg.get("force_rebuild", False))
        ),
    )
    if not trajectories:
        raise ValueError("Offline dataset produced zero trajectories.")
    validate_offline_dataset_contract(trajectories, dataset_cfg)
    validate_replay_audit_contract(dataset_cfg)

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    dump_json(output_dir / "resolved_config.json", config)

    summary = summarize_trajectories(trajectories)
    summary["source"] = dataset_source
    label_counts: dict[str, int] = {}
    for trajectory in trajectories:
        label = format(float(trajectory.trajectory_label), ".12g")
        label_counts[label] = label_counts.get(label, 0) + 1
    summary["outcome_histogram"] = dict(
        sorted(label_counts.items(), key=lambda item: float(item[0]))
    )
    source_paths = dataset_source if isinstance(dataset_source, list) else [dataset_source]
    summary["source_sha256"] = {
        str(path): _file_sha256(Path(path))
        for path in source_paths
        if Path(path).is_file()
    }
    benchmark_label = ",".join(summary.get("benchmark_counts", {})) or str(
        dataset_cfg.get("benchmark_name", dataset_cfg.get("name", "offline"))
    )
    dump_json(output_dir / "dataset_summary.json", summary)

    replay_capacity = int(
        dataset_cfg.get(
            "replay_buffer_size",
            max(training_cfg.replay_buffer_size, len(trajectories)),
        )
    )
    replay_buffer = TrajectoryReplayBuffer(capacity=replay_capacity)
    for trajectory in trajectories:
        replay_buffer.add_trajectory(trajectory)

    model = build_model_from_config(
        config,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_is_trainable=args.checkpoint_dir is not None,
    )
    resize_cfg = dict(config.get("model", {}))
    if bool(resize_cfg.get("resize_action_heads_to_universal", False)):
        init_action_name = str(resize_cfg.get("initialize_new_actions_from", "click"))
        init_action = MacroAction(init_action_name)
        model.resize_action_heads(
            len(UNIVERSAL_ACTION_ORDER),
            initialize_new_from=UNIVERSAL_ACTION_ORDER.index(init_action),
        )
    if args.checkpoint_dir is None:
        maybe_apply_lora(model, config)
        maybe_freeze_backbone(model, config)
    maybe_enable_gradient_checkpointing(model, config)
    trainer = StochasticTBRMTrainer(model, training_cfg)
    completed_iterations = 0
    if args.resume_training_state:
        completed_iterations = load_trainer_state(
            trainer,
            Path(args.checkpoint_dir).expanduser(),
        )

    checkpoint_every = int(output_cfg.get("checkpoint_every", 20))
    log_every = int(output_cfg.get("log_every", 1))
    metrics_path = output_dir / "metrics.jsonl"
    warm_start_cfg = dict(config.get("warm_start", {}))
    bc_warm_start_steps = int(
        warm_start_cfg.get(
            "steps",
            warm_start_cfg.get("bc_steps", 0),
        )
    )
    bc_batch_size = int(
        warm_start_cfg.get(
            "batch_size",
            warm_start_cfg.get("bc_batch_size", training_cfg.transition_batch_size),
        )
    )
    bc_micro_batch_size = int(
        warm_start_cfg.get(
            "micro_batch_size",
            warm_start_cfg.get("bc_micro_batch_size", bc_batch_size),
        )
    )
    bc_temperature = float(
        warm_start_cfg.get(
            "temperature",
            warm_start_cfg.get("bc_temperature", training_cfg.temperature),
        )
    )
    bc_log_every = int(warm_start_cfg.get("log_every", log_every))
    save_bc_checkpoint = bool(warm_start_cfg.get("save_checkpoint", True))
    bc_successful_trajectories_only = bool(
        warm_start_cfg.get("successful_trajectories_only", False)
    )

    bc_replay_buffer, bc_trajectories = build_behavior_cloning_replay_buffer(
        trajectories,
        capacity=replay_capacity,
        successful_trajectories_only=bc_successful_trajectories_only,
    )

    print(
        "Loaded offline dataset: "
        f"{summary['trajectories']} trajectories, "
        f"{summary['transitions']} transitions, "
        f"avg_label={summary['avg_label']:.4f}, "
        f"success_rate={summary['success_rate']:.3f}"
    )

    if bc_warm_start_steps > 0:
        bc_metrics_path = output_dir / "bc_warm_start_metrics.jsonl"
        print(
            "Running behavior-cloning warm start: "
            f"steps={bc_warm_start_steps}, "
            f"batch_size={bc_batch_size}, "
            f"micro_batch_size={bc_micro_batch_size}, "
            f"temperature={bc_temperature:.4f}, "
            f"trajectories={len(bc_trajectories)}/{len(trajectories)}, "
            f"successful_only={bc_successful_trajectories_only}"
        )
        for step in range(1, bc_warm_start_steps + 1):
            bc_metrics = trainer.train_behavior_cloning_step(
                bc_replay_buffer,
                batch_size=bc_batch_size,
                micro_batch_size=bc_micro_batch_size,
                temperature=bc_temperature,
            )
            record = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "step": step,
                "benchmark": benchmark_label,
                "dataset": summary,
                "warm_start": asdict(bc_metrics),
            }
            append_jsonl(bc_metrics_path, record)
            if step % bc_log_every == 0:
                print(
                    f"[bc {step:04d}] "
                    f"loss={bc_metrics.loss:.4f} "
                    f"acc={bc_metrics.accuracy:.4f} "
                    f"p_action={bc_metrics.selected_action_probability:.4f}"
                )
        if save_bc_checkpoint:
            bc_checkpoint_dir = output_dir / "bc_warm_start_checkpoint"
            model.save_checkpoint(
                bc_checkpoint_dir,
                metadata={
                    "iteration": 0,
                    "warm_start_steps": bc_warm_start_steps,
                    "warm_start_batch_size": bc_batch_size,
                    "warm_start_micro_batch_size": bc_micro_batch_size,
                    "warm_start_temperature": bc_temperature,
                    "warm_start_successful_trajectories_only": (
                        bc_successful_trajectories_only
                    ),
                    "warm_start_trajectories": len(bc_trajectories),
                    "benchmark": benchmark_label,
                    "config_path": str(Path(args.config).resolve()),
                    "dataset_source": dataset_source,
                    "dataset_summary": summary,
                    "initial_checkpoint_dir": args.checkpoint_dir,
                },
            )
            save_trainer_state(trainer, bc_checkpoint_dir, iteration=0)

    for iteration in range(completed_iterations + 1, training_cfg.outer_iterations + 1):
        step_metrics = trainer.train_outer_step(replay_buffer)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "iteration": iteration,
            "benchmark": benchmark_label,
            "dataset": summary,
            "training": asdict(step_metrics),
        }
        append_jsonl(metrics_path, record)

        if iteration % log_every == 0:
            print(
                f"[iter {iteration:04d}] "
                f"traj_loss={step_metrics.trajectory_loss:.4f} "
                f"xi_loss={step_metrics.xi_loss:.4f} "
                f"replay={step_metrics.replay_trajectories}/"
                f"{step_metrics.replay_transitions} "
                f"batch_outcomes={step_metrics.trajectory_successes}/"
                f"{step_metrics.trajectory_failures}"
            )

        if iteration % checkpoint_every == 0:
            checkpoint_dir = checkpoints_dir / f"iter_{iteration:04d}"
            model.save_checkpoint(
                checkpoint_dir,
                metadata={
                    "iteration": iteration,
                    "benchmark": benchmark_label,
                    "config_path": str(Path(args.config).resolve()),
                    "dataset_source": dataset_source,
                    "dataset_summary": summary,
                    "initial_checkpoint_dir": args.checkpoint_dir,
                },
            )
            save_trainer_state(trainer, checkpoint_dir, iteration=iteration)

    final_checkpoint_dir = output_dir / "final_checkpoint"
    model.save_checkpoint(
        final_checkpoint_dir,
        metadata={
            "iteration": training_cfg.outer_iterations,
            "benchmark": benchmark_label,
            "config_path": str(Path(args.config).resolve()),
            "dataset_source": dataset_source,
            "dataset_summary": summary,
            "initial_checkpoint_dir": args.checkpoint_dir,
        },
    )
    save_trainer_state(
        trainer,
        final_checkpoint_dir,
        iteration=training_cfg.outer_iterations,
    )


if __name__ == "__main__":
    main()
