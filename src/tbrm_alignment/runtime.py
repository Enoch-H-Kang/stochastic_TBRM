"""Shared runtime helpers for train/eval entrypoints."""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import random
from typing import Any

import torch
import yaml

from .policy import MacroActionPolicyConfig, make_rollout_policy
from .stochastic_tbrm import StochasticTBRMConfig, StochasticTBRMModel
from .usergym_adapter import UserGymAdapter


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def dump_json(path: str | Path, payload: Any) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def append_jsonl(path: str | Path, payload: Any) -> None:
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def parse_torch_dtype(value: Any) -> torch.dtype | None:
    if value is None:
        return None
    if isinstance(value, torch.dtype):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"none", ""}:
        return None
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if normalized not in mapping:
        raise ValueError(f"Unsupported torch dtype '{value}'.")
    return mapping[normalized]


def parse_device_map(value: Any) -> str | dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"", "none", "null"}:
        return None
    return value


def set_global_seed(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def maybe_configure_attention_backend(config: dict[str, Any]) -> None:
    backend = str(
        os.environ.get("TBRM_ATTENTION_BACKEND")
        or config.get("runtime", {}).get("attention_backend", "")
    ).strip().lower()
    if backend not in {"math", "eager"}:
        return
    if not torch.cuda.is_available():
        return
    torch.backends.cuda.enable_math_sdp(True)
    if hasattr(torch.backends.cuda, "enable_flash_sdp"):
        torch.backends.cuda.enable_flash_sdp(False)
    if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)


def build_model_from_config(
    config: dict[str, Any],
    *,
    checkpoint_dir: str | Path | None = None,
    checkpoint_is_trainable: bool = False,
) -> StochasticTBRMModel:
    model_cfg = deepcopy(config.get("model", {}))
    dtype = parse_torch_dtype(model_cfg.pop("torch_dtype", None))
    device_map = parse_device_map(model_cfg.pop("device_map", None))
    trust_remote_code = bool(model_cfg.pop("trust_remote_code", True))
    base_model_revision = model_cfg.pop("base_model_revision", None)
    # Training-time wrapper flags belong to later setup stages, not HF model loading.
    model_cfg.pop("gradient_checkpointing", None)
    model_cfg.pop("use_lora", None)
    model_cfg.pop("freeze_backbone", None)
    model_cfg.pop("lora_r", None)
    model_cfg.pop("lora_alpha", None)
    model_cfg.pop("lora_dropout", None)
    model_cfg.pop("lora_bias", None)
    model_cfg.pop("lora_target_modules", None)
    model_cfg.pop("lora_task_type", None)
    model_cfg.pop("resize_action_heads_to_universal", None)
    model_cfg.pop("initialize_new_actions_from", None)

    if checkpoint_dir is not None:
        model = StochasticTBRMModel.from_checkpoint(
            checkpoint_dir,
            torch_dtype=dtype,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
            base_model_revision=base_model_revision,
            is_trainable=checkpoint_is_trainable,
        )
    else:
        model_name = model_cfg.pop("name")
        if base_model_revision is not None:
            model_cfg["revision"] = base_model_revision
        max_state_length = int(
            config.get("training", {}).get(
                "max_state_length",
                config.get("rollout", {}).get("max_state_length", 2048),
            )
        )
        model = StochasticTBRMModel.from_pretrained(
            model_name,
            max_state_length=max_state_length,
            trust_remote_code=trust_remote_code,
            torch_dtype=dtype,
            device_map=device_map,
            **model_cfg,
        )
    return model


def maybe_apply_lora(model: StochasticTBRMModel, config: dict[str, Any]) -> None:
    model_cfg = config.get("model", {})
    if not model_cfg.get("use_lora", False):
        return

    from peft import LoraConfig, TaskType, get_peft_model

    configured_task_type = model_cfg.get("lora_task_type")
    if configured_task_type is None:
        if model.backbone_loader == "sequence_classification":
            configured_task_type = "SEQ_CLS"
        elif model.backbone_loader == "auto_model":
            configured_task_type = "FEATURE_EXTRACTION"
        else:
            configured_task_type = "CAUSAL_LM"
    task_type = TaskType[str(configured_task_type).strip().upper()]

    lora_config = LoraConfig(
        r=int(model_cfg.get("lora_r", 32)),
        lora_alpha=int(model_cfg.get("lora_alpha", 64)),
        lora_dropout=float(model_cfg.get("lora_dropout", 0.0)),
        bias=str(model_cfg.get("lora_bias", "none")),
        task_type=task_type,
        target_modules=list(
            model_cfg.get(
                "lora_target_modules",
                [
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
            )
        ),
    )
    model.backbone = get_peft_model(model.backbone, lora_config)


def maybe_freeze_backbone(model: StochasticTBRMModel, config: dict[str, Any]) -> None:
    """Freeze the shared transformer for a train-only-the-heads ablation."""

    if not config.get("model", {}).get("freeze_backbone", False):
        return
    for parameter in model.backbone.parameters():
        parameter.requires_grad_(False)


def maybe_enable_gradient_checkpointing(model: StochasticTBRMModel, config: dict[str, Any]) -> None:
    if not config.get("model", {}).get("gradient_checkpointing", False):
        return
    if hasattr(model.backbone, "config"):
        model.backbone.config.use_cache = False
    if hasattr(model.backbone, "gradient_checkpointing_enable"):
        model.backbone.gradient_checkpointing_enable()


def build_adapter_from_config(config: dict[str, Any]) -> UserGymAdapter:
    benchmark_cfg = deepcopy(config.get("benchmark", {}))
    benchmark_name = benchmark_cfg.pop("name")
    env_overrides = benchmark_cfg.pop("env", {})
    return UserGymAdapter.from_benchmark(benchmark_name, env_overrides)


def build_policy_from_config(model: StochasticTBRMModel, adapter: UserGymAdapter, config: dict[str, Any]):
    rollout_cfg = deepcopy(config.get("rollout", {}))
    policy_config = MacroActionPolicyConfig(
        max_new_tokens=int(rollout_cfg.get("max_new_tokens", 96)),
        macro_action_temperature=float(rollout_cfg.get("macro_action_temperature", 1.0)),
        generation_temperature=float(rollout_cfg.get("generation_temperature", 0.8)),
        top_p=float(rollout_cfg.get("top_p", 0.95)),
        do_sample=bool(rollout_cfg.get("do_sample", True)),
        repetition_penalty=float(rollout_cfg.get("repetition_penalty", 1.05)),
    )
    return make_rollout_policy(model, adapter.config.action_schema, config=policy_config)


def build_training_config(config: dict[str, Any]) -> StochasticTBRMConfig:
    training_cfg = config.get("training", {})
    return StochasticTBRMConfig(
        gamma=float(training_cfg.get("gamma", 0.8)),
        outer_iterations=int(training_cfg.get("outer_iterations", 760)),
        aux_updates_per_step=int(training_cfg.get("aux_updates_per_step", 20)),
        trajectory_batch_size=int(training_cfg.get("trajectory_batch_size", 8)),
        trajectory_micro_batch_size=int(
            training_cfg.get("trajectory_micro_batch_size", 1)
        ),
        trajectory_eval_batch_size=int(
            training_cfg.get("trajectory_eval_batch_size", 64)
        ),
        balance_trajectory_outcomes=bool(
            training_cfg.get("balance_trajectory_outcomes", False)
        ),
        trajectory_failure_fraction=float(
            training_cfg.get("trajectory_failure_fraction", 0.5)
        ),
        transition_batch_size=int(training_cfg.get("transition_batch_size", 64)),
        replay_buffer_size=int(training_cfg.get("replay_buffer_size", 512)),
        learning_rate_q=float(training_cfg.get("learning_rate_q", 2.0e-6)),
        learning_rate_xi=float(training_cfg.get("learning_rate_xi", 1.0e-4)),
        q_optimizer=str(training_cfg.get("q_optimizer", "adamw")),
        xi_optimizer=str(training_cfg.get("xi_optimizer", "adamw")),
        weight_decay=float(training_cfg.get("weight_decay", 0.0)),
        max_state_length=int(training_cfg.get("max_state_length", 2048)),
        temperature=float(training_cfg.get("temperature", 1.0)),
    )
