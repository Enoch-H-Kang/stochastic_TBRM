"""Stochastic-TBRM data structures, replay buffer, and training scaffold."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path
import random
from typing import Any, Iterable, Sequence

import torch
from torch import nn
import torch.nn.functional as F

from .action_schema import (
    MacroAction,
    UNIVERSAL_ACTION_ORDER,
)
from .usergym_adapter import UserGymEpisodeRecord, UserGymStepRecord


def _action_mask_from_ids(
    valid_action_ids: Sequence[int],
    num_actions: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    mask = torch.zeros(num_actions, dtype=torch.bool, device=device)
    mask[list(valid_action_ids)] = True
    return mask


def masked_logsumexp(values: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    masked_values = values.masked_fill(~mask, torch.finfo(values.dtype).min)
    return torch.logsumexp(masked_values, dim=dim)


@dataclass(frozen=True)
class TurnTransition:
    benchmark_name: str
    episode_id: str
    task_id: str | None
    turn_index: int
    state_text: str
    next_state_text: str
    action_type: MacroAction
    action_id: int
    action_text: str
    action_payload_text: str
    valid_action_ids: tuple[int, ...]
    next_valid_action_ids: tuple[int, ...]
    reward: float
    done: bool
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TrajectoryExample:
    benchmark_name: str
    episode_id: str
    task_id: str | None
    transitions: tuple[TurnTransition, ...]
    trajectory_label: float
    total_reward: float
    success: bool


def trajectory_example_from_episode(
    episode: UserGymEpisodeRecord,
    *,
    label_mode: str = "total_reward",
) -> TrajectoryExample:
    transitions = tuple(transition_from_step(step) for step in episode.steps)
    if label_mode == "total_reward":
        trajectory_label = episode.total_reward
    elif label_mode == "binary_success":
        trajectory_label = float(episode.success)
    else:
        raise ValueError(f"Unsupported label_mode '{label_mode}'.")

    return TrajectoryExample(
        benchmark_name=episode.benchmark_name,
        episode_id=episode.episode_id,
        task_id=episode.task_id,
        transitions=transitions,
        trajectory_label=float(trajectory_label),
        total_reward=float(episode.total_reward),
        success=bool(episode.success),
    )


def transition_from_step(step: UserGymStepRecord) -> TurnTransition:
    valid_ids = tuple(
        UNIVERSAL_ACTION_ORDER.index(action) for action in step.valid_action_types
    )
    next_valid_ids = tuple(
        UNIVERSAL_ACTION_ORDER.index(action) for action in step.next_valid_action_types
    )
    return TurnTransition(
        benchmark_name=step.benchmark_name,
        episode_id=step.episode_id,
        task_id=step.task_id,
        turn_index=step.turn_index,
        state_text=step.state_text,
        next_state_text=step.next_state_text,
        action_type=step.action_type,
        action_id=UNIVERSAL_ACTION_ORDER.index(step.action_type),
        action_text=step.action_text,
        action_payload_text=step.action_payload_text,
        valid_action_ids=valid_ids,
        next_valid_action_ids=next_valid_ids,
        reward=step.reward,
        done=step.done,
        metadata=dict(step.info),
    )


@dataclass
class StochasticTBRMConfig:
    gamma: float = 0.8
    outer_iterations: int = 760
    aux_updates_per_step: int = 20
    trajectory_batch_size: int = 8
    trajectory_micro_batch_size: int = 1
    trajectory_eval_batch_size: int = 64
    balance_trajectory_outcomes: bool = False
    trajectory_failure_fraction: float = 0.5
    transition_batch_size: int = 64
    replay_buffer_size: int = 512
    learning_rate_q: float = 2.0e-6
    learning_rate_xi: float = 1.0e-4
    q_optimizer: str = "adamw"
    xi_optimizer: str = "adamw"
    weight_decay: float = 0.0
    max_state_length: int = 2048
    temperature: float = 1.0


@dataclass
class StochasticTBRMStepMetrics:
    xi_loss: float
    trajectory_loss: float
    replay_trajectories: int
    replay_transitions: int
    trajectory_successes: int
    trajectory_failures: int


@dataclass
class BehaviorCloningStepMetrics:
    loss: float
    accuracy: float
    selected_action_probability: float
    replay_transitions: int


class TrajectoryReplayBuffer:
    """Short rolling buffer over recent UserGym trajectories and transitions."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self._trajectories: deque[TrajectoryExample] = deque(maxlen=capacity)
        self._transitions: deque[TurnTransition] = deque(maxlen=max(1, capacity * 32))

    def __len__(self) -> int:
        return len(self._trajectories)

    @property
    def num_transitions(self) -> int:
        return len(self._transitions)

    def add_episode(self, episode: UserGymEpisodeRecord, *, label_mode: str = "total_reward") -> None:
        self.add_trajectory(trajectory_example_from_episode(episode, label_mode=label_mode))

    def add_trajectory(self, trajectory: TrajectoryExample) -> None:
        self._trajectories.append(trajectory)
        self._transitions.extend(trajectory.transitions)

    def add_episodes(
        self,
        episodes: Iterable[UserGymEpisodeRecord],
        *,
        label_mode: str = "total_reward",
    ) -> None:
        for episode in episodes:
            self.add_episode(episode, label_mode=label_mode)

    def sample_trajectories(self, batch_size: int) -> list[TrajectoryExample]:
        return _sample_with_replacement(list(self._trajectories), batch_size)

    def sample_trajectories_by_outcome(
        self,
        batch_size: int,
        *,
        failure_fraction: float = 0.5,
    ) -> list[TrajectoryExample]:
        """Sample a class-balanced batch when both success outcomes exist."""

        if not 0.0 <= failure_fraction <= 1.0:
            raise ValueError("failure_fraction must be in [0, 1]")
        trajectories = list(self._trajectories)
        successful = [trajectory for trajectory in trajectories if trajectory.success]
        failed = [trajectory for trajectory in trajectories if not trajectory.success]
        if not successful or not failed:
            return _sample_with_replacement(trajectories, batch_size)
        failure_count = min(batch_size, max(0, round(batch_size * failure_fraction)))
        success_count = batch_size - failure_count
        batch = _sample_with_replacement(failed, failure_count)
        batch.extend(_sample_with_replacement(successful, success_count))
        random.shuffle(batch)
        return batch

    def sample_transitions(self, batch_size: int) -> list[TurnTransition]:
        return _sample_with_replacement(list(self._transitions), batch_size)


def _sample_with_replacement[T](items: Sequence[T], batch_size: int) -> list[T]:
    if not items:
        raise ValueError("Cannot sample from an empty replay buffer.")
    if len(items) >= batch_size:
        return random.sample(list(items), batch_size)
    return random.choices(list(items), k=batch_size)


class StochasticTBRMModel(nn.Module):
    """Shared-backbone macro-action Q/xi model."""

    def __init__(
        self,
        backbone: nn.Module,
        tokenizer: Any,
        *,
        num_actions: int = len(UNIVERSAL_ACTION_ORDER),
        max_state_length: int = 2048,
        backbone_loader: str = "causal_lm",
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.num_actions = num_actions
        self.max_state_length = max_state_length
        self.backbone_loader = backbone_loader

        hidden_size = self._infer_hidden_size(backbone)
        self.q_head = nn.Linear(hidden_size, num_actions)
        self.xi_head = nn.Linear(hidden_size, num_actions)
        first_param = next(self.backbone.parameters())
        head_device = first_param.device
        head_dtype = first_param.dtype
        self.q_head.to(device=head_device, dtype=head_dtype)
        self.xi_head.to(device=head_device, dtype=head_dtype)

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        *,
        num_actions: int = len(UNIVERSAL_ACTION_ORDER),
        max_state_length: int = 2048,
        trust_remote_code: bool = True,
        torch_dtype: torch.dtype | str | None = None,
        device_map: str | dict[str, Any] | None = None,
        backbone_loader: str = "causal_lm",
        **extra_model_kwargs: Any,
    ) -> "StochasticTBRMModel":
        from transformers import (
            AutoModel,
            AutoModelForCausalLM,
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        tokenizer_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
        if extra_model_kwargs.get("revision") is not None:
            tokenizer_kwargs["revision"] = extra_model_kwargs["revision"]
        tokenizer = AutoTokenizer.from_pretrained(model_name, **tokenizer_kwargs)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
        if torch_dtype is not None:
            model_kwargs["dtype"] = torch_dtype
        if device_map is not None:
            model_kwargs["device_map"] = device_map
        model_kwargs.update(extra_model_kwargs)

        normalized_loader = backbone_loader.strip().lower()
        if normalized_loader in {"causal_lm", "causal", "lm"}:
            backbone = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
            normalized_loader = "causal_lm"
        elif normalized_loader in {"sequence_classification", "seq_cls", "reward_model"}:
            backbone = AutoModelForSequenceClassification.from_pretrained(model_name, **model_kwargs)
            normalized_loader = "sequence_classification"
        elif normalized_loader in {"auto_model", "base_model", "encoder", "feature_extraction"}:
            backbone = AutoModel.from_pretrained(model_name, **model_kwargs)
            normalized_loader = "auto_model"
        else:
            raise ValueError(f"Unsupported backbone_loader '{backbone_loader}'.")
        return cls(
            backbone=backbone,
            tokenizer=tokenizer,
            num_actions=num_actions,
            max_state_length=max_state_length,
            backbone_loader=normalized_loader,
        )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def q_parameters(self) -> list[nn.Parameter]:
        params = list(self.backbone.parameters()) + list(self.q_head.parameters())
        return [param for param in params if param.requires_grad]

    def xi_parameters(self) -> list[nn.Parameter]:
        return [param for param in self.xi_head.parameters() if param.requires_grad]

    def encode_states(self, state_texts: Sequence[str]) -> torch.Tensor:
        encoded = self.tokenizer(
            list(state_texts),
            padding=True,
            truncation=True,
            max_length=self.max_state_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        outputs = self._forward_backbone_for_hidden_states(encoded)
        if hasattr(outputs, "last_hidden_state"):
            hidden = outputs.last_hidden_state
        else:
            hidden = outputs.hidden_states[-1]
        attention_mask = encoded["attention_mask"]
        last_indices = attention_mask.sum(dim=1) - 1
        batch_indices = torch.arange(hidden.size(0), device=hidden.device)
        return hidden[batch_indices, last_indices]

    def q_values(self, state_texts: Sequence[str]) -> torch.Tensor:
        embeddings = self.encode_states(state_texts)
        return self.q_head(embeddings)

    def xi_values(self, state_texts: Sequence[str], *, detach_encoder: bool = False) -> torch.Tensor:
        if detach_encoder:
            with torch.no_grad():
                embeddings = self.encode_states(state_texts)
        else:
            embeddings = self.encode_states(state_texts)
        if detach_encoder:
            embeddings = embeddings.detach()
        return self.xi_head(embeddings)

    def selected_q_values(self, state_texts: Sequence[str], action_ids: torch.Tensor) -> torch.Tensor:
        values = self.q_values(state_texts)
        return values.gather(1, action_ids.view(-1, 1)).squeeze(1)

    def selected_xi_values(
        self,
        state_texts: Sequence[str],
        action_ids: torch.Tensor,
        *,
        detach_encoder: bool = False,
    ) -> torch.Tensor:
        values = self.xi_values(state_texts, detach_encoder=detach_encoder)
        return values.gather(1, action_ids.view(-1, 1)).squeeze(1)

    def soft_values(
        self,
        state_texts: Sequence[str],
        valid_action_ids_batch: Sequence[Sequence[int]],
    ) -> torch.Tensor:
        q_values = self.q_values(state_texts)
        masks = torch.stack(
            [
                _action_mask_from_ids(valid_ids, self.num_actions, device=q_values.device)
                for valid_ids in valid_action_ids_batch
            ],
            dim=0,
        )
        return masked_logsumexp(q_values, masks, dim=-1)

    def macro_action_logits(
        self,
        state_texts: Sequence[str],
        valid_action_ids_batch: Sequence[Sequence[int]],
        *,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        q_values = self.q_values(state_texts) / max(temperature, 1e-6)
        masks = torch.stack(
            [
                _action_mask_from_ids(valid_ids, self.num_actions, device=q_values.device)
                for valid_ids in valid_action_ids_batch
            ],
            dim=0,
        )
        return q_values.masked_fill(~masks, torch.finfo(q_values.dtype).min)

    def resize_action_heads(
        self,
        num_actions: int,
        *,
        initialize_new_from: int | None = None,
    ) -> None:
        """Resize Q/xi heads while preserving existing action rows."""

        if num_actions == self.num_actions:
            return
        if num_actions < self.num_actions:
            raise ValueError(
                f"Cannot shrink action heads from {self.num_actions} to {num_actions}."
            )

        old_num_actions = self.num_actions
        old_q_head = self.q_head
        old_xi_head = self.xi_head
        hidden_size = old_q_head.in_features
        device = old_q_head.weight.device
        dtype = old_q_head.weight.dtype

        new_q_head = nn.Linear(hidden_size, num_actions).to(device=device, dtype=dtype)
        new_xi_head = nn.Linear(hidden_size, num_actions).to(device=device, dtype=dtype)
        with torch.no_grad():
            new_q_head.weight[:old_num_actions].copy_(old_q_head.weight)
            new_q_head.bias[:old_num_actions].copy_(old_q_head.bias)
            new_xi_head.weight[:old_num_actions].copy_(old_xi_head.weight)
            new_xi_head.bias[:old_num_actions].copy_(old_xi_head.bias)
            if initialize_new_from is not None:
                source = int(initialize_new_from)
                if not 0 <= source < old_num_actions:
                    raise ValueError(
                        f"initialize_new_from={source} is outside old action head size {old_num_actions}."
                    )
                for index in range(old_num_actions, num_actions):
                    new_q_head.weight[index].copy_(old_q_head.weight[source])
                    new_q_head.bias[index].copy_(old_q_head.bias[source])
                    new_xi_head.weight[index].copy_(old_xi_head.weight[source])
                    new_xi_head.bias[index].copy_(old_xi_head.bias[source])

        self.q_head = new_q_head
        self.xi_head = new_xi_head
        self.num_actions = num_actions

    def save_checkpoint(self, output_dir: str | Path, metadata: dict[str, Any] | None = None) -> None:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        backbone_dir = output_path / "backbone"
        tokenizer_dir = output_path / "tokenizer"
        backbone_dir.mkdir(parents=True, exist_ok=True)
        tokenizer_dir.mkdir(parents=True, exist_ok=True)

        self.backbone.save_pretrained(backbone_dir)
        self.tokenizer.save_pretrained(tokenizer_dir)

        torch.save(
            {
                "q_head": self.q_head.state_dict(),
                "xi_head": self.xi_head.state_dict(),
                "num_actions": self.num_actions,
                "max_state_length": self.max_state_length,
                "backbone_loader": self.backbone_loader,
            },
            output_path / "tbrm_heads.pt",
        )

        metadata_payload = dict(metadata or {})
        metadata_payload.setdefault("num_actions", self.num_actions)
        metadata_payload.setdefault("max_state_length", self.max_state_length)
        metadata_payload.setdefault("backbone_loader", self.backbone_loader)
        metadata_payload.setdefault(
            "universal_action_order",
            [action.value for action in UNIVERSAL_ACTION_ORDER],
        )
        with (output_path / "metadata.json").open("w", encoding="utf-8") as handle:
            json.dump(metadata_payload, handle, indent=2, sort_keys=True)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        *,
        torch_dtype: torch.dtype | str | None = None,
        device_map: str | dict[str, Any] | None = None,
        trust_remote_code: bool = True,
        base_model_revision: str | None = None,
        is_trainable: bool = False,
    ) -> "StochasticTBRMModel":
        from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

        checkpoint_path = Path(checkpoint_dir)
        backbone_dir = checkpoint_path / "backbone"
        tokenizer_dir = checkpoint_path / "tokenizer"
        heads_path = checkpoint_path / "tbrm_heads.pt"

        if not backbone_dir.exists():
            raise FileNotFoundError(f"Checkpoint backbone directory not found: {backbone_dir}")
        if not tokenizer_dir.exists():
            raise FileNotFoundError(f"Checkpoint tokenizer directory not found: {tokenizer_dir}")
        if not heads_path.exists():
            raise FileNotFoundError(f"Checkpoint head weights not found: {heads_path}")

        head_state = torch.load(heads_path, map_location="cpu")
        backbone_loader = str(head_state.get("backbone_loader", "causal_lm")).strip().lower()

        model_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
        if torch_dtype is not None:
            model_kwargs["dtype"] = torch_dtype
        if device_map is not None:
            model_kwargs["device_map"] = device_map

        if (backbone_dir / "adapter_config.json").exists():
            from peft import (
                PeftModelForCausalLM,
                PeftModelForFeatureExtraction,
                PeftModelForSequenceClassification,
            )

            with (backbone_dir / "adapter_config.json").open(encoding="utf-8") as handle:
                adapter_config = json.load(handle)
            base_model_name = adapter_config["base_model_name_or_path"]
            if base_model_revision is not None:
                model_kwargs["revision"] = base_model_revision
            if backbone_loader == "sequence_classification":
                base_model = AutoModelForSequenceClassification.from_pretrained(base_model_name, **model_kwargs)
                backbone = PeftModelForSequenceClassification.from_pretrained(
                    base_model, backbone_dir, is_trainable=is_trainable
                )
            elif backbone_loader == "auto_model":
                base_model = AutoModel.from_pretrained(base_model_name, **model_kwargs)
                backbone = PeftModelForFeatureExtraction.from_pretrained(
                    base_model, backbone_dir, is_trainable=is_trainable
                )
            else:
                base_model = AutoModelForCausalLM.from_pretrained(base_model_name, **model_kwargs)
                backbone = PeftModelForCausalLM.from_pretrained(
                    base_model, backbone_dir, is_trainable=is_trainable
                )
        else:
            if backbone_loader == "sequence_classification":
                backbone = AutoModelForSequenceClassification.from_pretrained(backbone_dir, **model_kwargs)
            elif backbone_loader == "auto_model":
                backbone = AutoModel.from_pretrained(backbone_dir, **model_kwargs)
            else:
                backbone = AutoModelForCausalLM.from_pretrained(backbone_dir, **model_kwargs)

        try:
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=trust_remote_code)
        except ValueError as exc:
            # Transformers 4.57 saves some fast tokenizers with the generic
            # `TokenizersBackend` class name, which AutoTokenizer cannot resolve.
            if "Tokenizer class TokenizersBackend" not in str(exc):
                raise
            from transformers import PreTrainedTokenizerFast

            tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = cls(
            backbone=backbone,
            tokenizer=tokenizer,
            num_actions=int(head_state["num_actions"]),
            max_state_length=int(head_state["max_state_length"]),
            backbone_loader=backbone_loader,
        )
        model.q_head.load_state_dict(head_state["q_head"])
        model.xi_head.load_state_dict(head_state["xi_head"])
        return model

    @staticmethod
    def _infer_hidden_size(backbone: nn.Module) -> int:
        config = getattr(backbone, "config", None)
        for attr in ("hidden_size", "n_embd", "d_model"):
            if config is not None and hasattr(config, attr):
                return int(getattr(config, attr))
        raise ValueError("Unable to infer hidden size from backbone config.")

    def _forward_backbone_for_hidden_states(self, encoded: dict[str, torch.Tensor]) -> Any:
        transformer = self._transformer_backbone()
        if transformer is not None:
            return transformer(
                **encoded,
                use_cache=False,
                return_dict=True,
            )

        kwargs = dict(
            **encoded,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        try:
            return self.backbone(**kwargs, logits_to_keep=1)
        except TypeError:
            try:
                return self.backbone(**kwargs, num_logits_to_keep=1)
            except TypeError:
                return self.backbone(**kwargs)

    def _transformer_backbone(self) -> nn.Module | None:
        candidates: list[Any] = []
        if hasattr(self.backbone, "get_base_model"):
            candidates.append(self.backbone.get_base_model())
        candidates.append(self.backbone)
        if hasattr(self.backbone, "base_model"):
            if hasattr(self.backbone.base_model, "model"):
                candidates.append(self.backbone.base_model.model)

        for candidate in candidates:
            for attr in ("model", "transformer"):
                module = getattr(candidate, attr, None)
                if isinstance(module, nn.Module):
                    return module
        return None


def transition_consistency_loss(
    model: StochasticTBRMModel,
    transitions: Sequence[TurnTransition],
) -> torch.Tensor:
    state_texts = [transition.state_text for transition in transitions]
    next_state_texts = [transition.next_state_text for transition in transitions]
    action_ids = torch.tensor(
        [transition.action_id for transition in transitions],
        dtype=torch.long,
        device=model.device,
    )

    with torch.no_grad():
        target_soft_values = model.soft_values(
            next_state_texts,
            [transition.next_valid_action_ids for transition in transitions],
        )
        done_mask = torch.tensor(
            [transition.done for transition in transitions],
            dtype=torch.bool,
            device=model.device,
        )
        target_soft_values = target_soft_values.masked_fill(done_mask, 0.0)
    predicted_xi = model.selected_xi_values(
        state_texts,
        action_ids,
        detach_encoder=True,
    )
    return F.mse_loss(predicted_xi, target_soft_values)


def trajectory_regression_loss(
    model: StochasticTBRMModel,
    trajectories: Sequence[TrajectoryExample],
    *,
    gamma: float,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for trajectory in trajectories:
        transitions = trajectory.transitions
        if not transitions:
            continue

        state_texts = [transition.state_text for transition in transitions]
        action_ids = torch.tensor(
            [transition.action_id for transition in transitions],
            dtype=torch.long,
            device=model.device,
        )
        q_values = model.selected_q_values(state_texts, action_ids)
        with torch.no_grad():
            xi_values = model.selected_xi_values(
                state_texts,
                action_ids,
                detach_encoder=True,
            )

        discounts = gamma ** torch.arange(
            len(transitions),
            dtype=q_values.dtype,
            device=model.device,
        )
        induced_return = torch.sum(discounts * (q_values - gamma * xi_values))
        target = torch.tensor(
            trajectory.trajectory_label,
            dtype=q_values.dtype,
            device=model.device,
        )
        losses.append((induced_return - target) ** 2)

    if not losses:
        return torch.zeros((), device=model.device)
    return torch.stack(losses).mean()


def backward_trajectory_regression_loss(
    model: StochasticTBRMModel,
    trajectory: TrajectoryExample,
    *,
    gamma: float,
    scale: float = 1.0,
    micro_batch_size: int = 1,
    eval_batch_size: int = 64,
) -> float | None:
    transitions = trajectory.transitions
    if not transitions:
        return None

    micro_batch_size = max(1, int(micro_batch_size))
    eval_batch_size = max(1, int(eval_batch_size))
    state_texts = [transition.state_text for transition in transitions]
    action_ids = torch.tensor(
        [transition.action_id for transition in transitions],
        dtype=torch.long,
        device=model.device,
    )
    discounts = gamma ** torch.arange(
        len(transitions),
        dtype=torch.float32,
        device=model.device,
    )

    with torch.no_grad():
        induced_return = torch.zeros((), dtype=torch.float32, device=model.device)
        for start in range(0, len(transitions), eval_batch_size):
            stop = min(start + eval_batch_size, len(transitions))
            batch_states = state_texts[start:stop]
            batch_action_ids = action_ids[start:stop]
            q_values = model.selected_q_values(batch_states, batch_action_ids)
            xi_values = model.selected_xi_values(
                batch_states,
                batch_action_ids,
                detach_encoder=True,
            )
            contributions = q_values.float() - gamma * xi_values.float()
            induced_return = induced_return + torch.sum(
                discounts[start:stop] * contributions
            )

        target = torch.tensor(
            trajectory.trajectory_label,
            dtype=induced_return.dtype,
            device=model.device,
        )
        error = induced_return - target
        loss_value = float((error**2).detach().cpu())

    # The surrogate has the same first-order gradient as the full squared
    # trajectory loss while allowing each state forward graph to be freed.
    for start in range(0, len(transitions), micro_batch_size):
        stop = min(start + micro_batch_size, len(transitions))
        q_values = model.selected_q_values(
            state_texts[start:stop],
            action_ids[start:stop],
        )
        coefficients = 2.0 * scale * discounts[start:stop] * error.detach()
        torch.sum(coefficients * q_values.float()).backward()

    return loss_value


class StochasticTBRMTrainer:
    """Double-stop-gradient trainer over a replay buffer of trajectories."""

    def __init__(self, model: StochasticTBRMModel, config: StochasticTBRMConfig):
        self.model = model
        self.config = config
        self.q_optimizer = self._build_optimizer(
            self.model.q_parameters(),
            optimizer_name=config.q_optimizer,
            learning_rate=config.learning_rate_q,
            weight_decay=config.weight_decay,
        )
        self.xi_optimizer = self._build_optimizer(
            self.model.xi_parameters(),
            optimizer_name=config.xi_optimizer,
            learning_rate=config.learning_rate_xi,
            weight_decay=config.weight_decay,
        )

    def optimizer_state_dict(self) -> dict[str, Any]:
        return {
            "q_optimizer": self.q_optimizer.state_dict(),
            "xi_optimizer": self.xi_optimizer.state_dict(),
        }

    def load_optimizer_state_dict(self, state: dict[str, Any]) -> None:
        self.q_optimizer.load_state_dict(state["q_optimizer"])
        self.xi_optimizer.load_state_dict(state["xi_optimizer"])

    @staticmethod
    def _build_optimizer(
        parameters: Sequence[nn.Parameter],
        *,
        optimizer_name: str,
        learning_rate: float,
        weight_decay: float,
    ) -> torch.optim.Optimizer:
        params = [param for param in parameters if param.requires_grad]
        if not params:
            raise ValueError("Optimizer received no trainable parameters.")

        normalized = optimizer_name.strip().lower()
        if normalized == "adamw":
            return torch.optim.AdamW(
                params,
                lr=learning_rate,
                weight_decay=weight_decay,
            )
        if normalized == "adafactor":
            from transformers import Adafactor

            return Adafactor(
                params,
                lr=learning_rate,
                weight_decay=weight_decay,
                scale_parameter=False,
                relative_step=False,
                warmup_init=False,
            )
        raise ValueError(f"Unsupported optimizer '{optimizer_name}'.")

    def train_outer_step(self, replay_buffer: TrajectoryReplayBuffer) -> StochasticTBRMStepMetrics:
        if len(replay_buffer) == 0 or replay_buffer.num_transitions == 0:
            raise ValueError("Replay buffer must contain both trajectories and transitions.")

        xi_loss_value = 0.0
        for _ in range(self.config.aux_updates_per_step):
            transition_batch = replay_buffer.sample_transitions(self.config.transition_batch_size)
            xi_loss = transition_consistency_loss(self.model, transition_batch)
            self.xi_optimizer.zero_grad(set_to_none=True)
            xi_loss.backward()
            self.xi_optimizer.step()
            xi_loss_value = float(xi_loss.detach().cpu())

        self.q_optimizer.zero_grad(set_to_none=True)
        if self.config.balance_trajectory_outcomes:
            trajectory_batch = replay_buffer.sample_trajectories_by_outcome(
                self.config.trajectory_batch_size,
                failure_fraction=self.config.trajectory_failure_fraction,
            )
        else:
            trajectory_batch = replay_buffer.sample_trajectories(
                self.config.trajectory_batch_size
            )
        trajectory_loss_values: list[float] = []
        for trajectory in trajectory_batch:
            loss_value = backward_trajectory_regression_loss(
                self.model,
                trajectory,
                gamma=self.config.gamma,
                scale=1.0 / max(1, len(trajectory_batch)),
                micro_batch_size=self.config.trajectory_micro_batch_size,
                eval_batch_size=self.config.trajectory_eval_batch_size,
            )
            if loss_value is not None:
                trajectory_loss_values.append(loss_value)
        self.q_optimizer.step()
        trajectory_loss_value = (
            sum(trajectory_loss_values) / len(trajectory_loss_values)
            if trajectory_loss_values
            else 0.0
        )

        return StochasticTBRMStepMetrics(
            xi_loss=xi_loss_value,
            trajectory_loss=trajectory_loss_value,
            replay_trajectories=len(replay_buffer),
            replay_transitions=replay_buffer.num_transitions,
            trajectory_successes=sum(
                trajectory.success for trajectory in trajectory_batch
            ),
            trajectory_failures=sum(
                not trajectory.success for trajectory in trajectory_batch
            ),
        )

    def train_behavior_cloning_step(
        self,
        replay_buffer: TrajectoryReplayBuffer,
        *,
        batch_size: int,
        micro_batch_size: int | None = None,
        temperature: float = 1.0,
    ) -> BehaviorCloningStepMetrics:
        if replay_buffer.num_transitions == 0:
            raise ValueError("Replay buffer must contain transitions for behavior cloning.")

        transition_batch = replay_buffer.sample_transitions(batch_size)
        micro_batch_size = micro_batch_size or batch_size
        micro_batch_size = max(1, min(int(micro_batch_size), batch_size))
        self.q_optimizer.zero_grad(set_to_none=True)

        weighted_loss = 0.0
        correct = 0.0
        selected_probability_sum = 0.0
        total = 0
        for start in range(0, len(transition_batch), micro_batch_size):
            micro_batch = transition_batch[start : start + micro_batch_size]
            state_texts = [transition.state_text for transition in micro_batch]
            valid_action_ids_batch = [
                transition.valid_action_ids for transition in micro_batch
            ]
            action_ids = torch.tensor(
                [transition.action_id for transition in micro_batch],
                dtype=torch.long,
                device=self.model.device,
            )

            logits = self.model.macro_action_logits(
                state_texts,
                valid_action_ids_batch,
                temperature=temperature,
            )
            loss = F.cross_entropy(logits.float(), action_ids)
            scale = len(micro_batch) / max(1, len(transition_batch))
            (loss * scale).backward()

            with torch.no_grad():
                probabilities = torch.softmax(logits.float(), dim=-1)
                selected_probs = probabilities.gather(1, action_ids.view(-1, 1)).squeeze(1)
                predictions = torch.argmax(logits, dim=-1)
                weighted_loss += float(loss.detach().cpu()) * len(micro_batch)
                correct += float((predictions == action_ids).float().sum().detach().cpu())
                selected_probability_sum += float(selected_probs.sum().detach().cpu())
                total += len(micro_batch)

        self.q_optimizer.step()

        return BehaviorCloningStepMetrics(
            loss=weighted_loss / max(1, total),
            accuracy=correct / max(1, total),
            selected_action_probability=selected_probability_sum / max(1, total),
            replay_transitions=replay_buffer.num_transitions,
        )

    def train(
        self,
        replay_buffer: TrajectoryReplayBuffer,
        *,
        num_outer_steps: int | None = None,
    ) -> list[StochasticTBRMStepMetrics]:
        outer_steps = num_outer_steps or self.config.outer_iterations
        metrics: list[StochasticTBRMStepMetrics] = []
        for _ in range(outer_steps):
            metrics.append(self.train_outer_step(replay_buffer))
        return metrics
