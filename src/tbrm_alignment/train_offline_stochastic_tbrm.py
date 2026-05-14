"""Train stochastic-TBRM from a static offline trajectory dataset."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
    set_global_seed,
)
from .sotopia_pi_adapter import (
    load_sotopia_pi_trajectories,
    sotopia_pi_config_from_dict,
)
from .stochastic_tbrm import StochasticTBRMTrainer, TrajectoryReplayBuffer
from .action_schema import MacroAction, UNIVERSAL_ACTION_ORDER


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument(
        "--output-dir",
        help="Optional override for output.dir in the YAML config.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        help="Optional stochastic-TBRM checkpoint to continue training from.",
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
        extra_trajectories = load_trajectory_jsonl(extra_path)
        trajectories.extend(extra_trajectories)
        source_items.append(str(extra_path))

    return trajectories, source_items if len(source_items) > 1 else source


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    maybe_configure_attention_backend(config)

    if args.output_dir:
        config.setdefault("output", {})["dir"] = args.output_dir

    output_cfg = config.setdefault("output", {})
    output_dir = Path(output_cfg.get("dir", "runs/offline_stochastic_tbrm"))
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = output_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    dump_json(output_dir / "resolved_config.json", config)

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

    summary = summarize_trajectories(trajectories)
    summary["source"] = dataset_source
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

    model = build_model_from_config(config, checkpoint_dir=args.checkpoint_dir)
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
    maybe_enable_gradient_checkpointing(model, config)
    trainer = StochasticTBRMTrainer(model, training_cfg)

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
            f"temperature={bc_temperature:.4f}"
        )
        for step in range(1, bc_warm_start_steps + 1):
            bc_metrics = trainer.train_behavior_cloning_step(
                replay_buffer,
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
            model.save_checkpoint(
                output_dir / "bc_warm_start_checkpoint",
                metadata={
                    "iteration": 0,
                    "warm_start_steps": bc_warm_start_steps,
                    "warm_start_batch_size": bc_batch_size,
                    "warm_start_micro_batch_size": bc_micro_batch_size,
                    "warm_start_temperature": bc_temperature,
                    "benchmark": benchmark_label,
                    "config_path": str(Path(args.config).resolve()),
                    "dataset_source": dataset_source,
                    "initial_checkpoint_dir": args.checkpoint_dir,
                },
            )

    for iteration in range(1, training_cfg.outer_iterations + 1):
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
                f"{step_metrics.replay_transitions}"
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
                    "initial_checkpoint_dir": args.checkpoint_dir,
                },
            )

    model.save_checkpoint(
        output_dir / "final_checkpoint",
        metadata={
            "iteration": training_cfg.outer_iterations,
            "benchmark": benchmark_label,
            "config_path": str(Path(args.config).resolve()),
            "dataset_source": dataset_source,
            "initial_checkpoint_dir": args.checkpoint_dir,
        },
    )


if __name__ == "__main__":
    main()
