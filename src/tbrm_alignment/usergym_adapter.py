"""UserGym environment loading and trajectory serialization helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
import importlib
import json
from pathlib import Path
import time
import uuid
from typing import Any, Callable, Protocol

from .action_schema import (
    ActionSchema,
    MacroAction,
    ParsedAction,
    benchmark_action_schema,
    benchmark_valid_actions,
    normalize_benchmark_name,
)


@dataclass(frozen=True)
class UserGymEnvironmentSpec:
    benchmark_name: str
    module_name: str
    env_class_name: str
    config_factory_name: str = "get_default_config"
    default_schema: ActionSchema | None = None
    default_config_overrides: dict[str, Any] = field(default_factory=dict)


_ENVIRONMENT_SPECS: dict[str, UserGymEnvironmentSpec] = {
    "functiongym": UserGymEnvironmentSpec(
        "FunctionGym",
        "functiongym",
        "FunctionEnv",
        default_config_overrides={"data_mode": "random"},
    ),
    "intentiongym": UserGymEnvironmentSpec("IntentionGym", "intentiongym", "IntentionEnv"),
    "persuadegym": UserGymEnvironmentSpec("PersuadeGym", "persuadegym", "PersuadeEnv"),
    "searchgym": UserGymEnvironmentSpec("SearchGym", "searchgym", "SearchEnv"),
    "taugym": UserGymEnvironmentSpec("TauGym", "taugym", "TauEnv"),
    "telepathygym": UserGymEnvironmentSpec("TelepathyGym", "telepathygym", "TelepathyEnv"),
    "travelgym": UserGymEnvironmentSpec("TravelGym", "travelgym", "TravelEnv"),
    "turtlegym": UserGymEnvironmentSpec("TurtleGym", "turtlegym", "StoryEnv"),
}


def available_usergym_benchmarks() -> tuple[str, ...]:
    return tuple(spec.benchmark_name for spec in _ENVIRONMENT_SPECS.values())


def _load_data_source_file(path: str | Path) -> list[str]:
    data_path = Path(path).expanduser().resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"data_source_file not found: {data_path}")

    if data_path.suffix.lower() == ".json":
        with data_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, list) or not all(isinstance(item, str) for item in payload):
            raise ValueError(f"Expected JSON list[str] in data_source_file: {data_path}")
        return payload

    with data_path.open("r", encoding="utf-8") as handle:
        lines = [line.strip() for line in handle if line.strip()]
    if not lines:
        raise ValueError(f"No task ids found in data_source_file: {data_path}")
    return lines


def make_usergym_env(benchmark_name: str, config_overrides: dict[str, Any] | None = None) -> Any:
    """Lazily construct a UserGym environment."""

    normalized = normalize_benchmark_name(benchmark_name)
    if normalized not in _ENVIRONMENT_SPECS:
        available = ", ".join(sorted(_ENVIRONMENT_SPECS))
        raise KeyError(f"Unknown benchmark '{benchmark_name}'. Available: {available}")

    spec = _ENVIRONMENT_SPECS[normalized]
    module = importlib.import_module(spec.module_name)
    config_factory = getattr(module, spec.config_factory_name)
    env_class = getattr(module, spec.env_class_name)

    config = config_factory()
    merged_overrides = dict(spec.default_config_overrides)
    merged_overrides.update(config_overrides or {})
    data_source_file = merged_overrides.pop("data_source_file", None)
    if data_source_file is not None:
        merged_overrides["data_source"] = _load_data_source_file(data_source_file)
        merged_overrides.setdefault("data_mode", "list")
    for key, value in merged_overrides.items():
        setattr(config, key, value)

    if hasattr(config, "validate"):
        config.validate()
    return env_class(config)


def _json_default(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _dump_compact(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True, ensure_ascii=True, default=_json_default)


def _extract_feedback(observation: Any) -> str:
    if isinstance(observation, dict):
        if "feedback" in observation:
            return str(observation["feedback"])
        return _dump_compact(observation)
    return str(observation)


def _extract_task_id(info: dict[str, Any]) -> str | None:
    for key in ("task_id", "function_id", "id"):
        if key in info and info[key]:
            return str(info[key])
    return None


def _remaining_observation_fields(observation: Any) -> dict[str, Any]:
    if not isinstance(observation, dict):
        return {}
    return {key: value for key, value in observation.items() if key != "feedback"}


def _render_info_subset(info: dict[str, Any]) -> dict[str, Any]:
    keys = ("task_id", "function_id", "rule", "expected_result", "step_count", "total_reward")
    return {key: info[key] for key in keys if key in info}


@dataclass(frozen=True)
class UserGymStepRecord:
    benchmark_name: str
    episode_id: str
    task_id: str | None
    turn_index: int
    state_text: str
    action_text: str
    action_payload_text: str
    parsed_action: ParsedAction
    observation_text: str
    next_state_text: str
    reward: float
    terminated: bool
    truncated: bool
    done: bool
    valid_action_types: tuple[MacroAction, ...]
    next_valid_action_types: tuple[MacroAction, ...]
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def action_type(self) -> MacroAction:
        return self.parsed_action.macro_action


@dataclass
class UserGymEpisodeRecord:
    benchmark_name: str
    episode_id: str
    task_id: str | None
    initial_state_text: str
    reset_observation: dict[str, Any] | Any
    reset_info: dict[str, Any]
    valid_action_types: tuple[MacroAction, ...]
    steps: list[UserGymStepRecord] = field(default_factory=list)

    @property
    def total_reward(self) -> float:
        return float(sum(step.reward for step in self.steps))

    @property
    def done(self) -> bool:
        return bool(self.steps and self.steps[-1].done)

    @property
    def num_turns(self) -> int:
        return len(self.steps)

    @property
    def final_info(self) -> dict[str, Any]:
        return self.steps[-1].info if self.steps else self.reset_info

    @property
    def success(self) -> bool:
        final_info = self.final_info
        if "answered_correctly" in final_info:
            return bool(final_info["answered_correctly"])
        if "success" in final_info:
            return bool(final_info["success"])
        return self.total_reward > 0.0


@dataclass(frozen=True)
class UserGymAdapterConfig:
    benchmark_name: str
    action_schema: ActionSchema
    include_observation_fields: bool = True
    include_info_subset: bool = True
    include_history: bool = True


class RolloutPolicy(Protocol):
    def __call__(
        self,
        state_text: str,
        valid_action_types: tuple[MacroAction, ...],
        episode: UserGymEpisodeRecord,
    ) -> str: ...


class UserGymAdapter:
    """Serialize UserGym episodes into state/action/observation trajectories."""

    def __init__(self, env: Any, config: UserGymAdapterConfig):
        self.env = env
        self.config = config
        self._current_observation: Any | None = None
        self._current_info: dict[str, Any] | None = None
        self._episode: UserGymEpisodeRecord | None = None

    @classmethod
    def from_benchmark(
        cls,
        benchmark_name: str,
        config_overrides: dict[str, Any] | None = None,
    ) -> "UserGymAdapter":
        env = make_usergym_env(benchmark_name, config_overrides=config_overrides)
        action_schema = benchmark_action_schema(benchmark_name)
        return cls(
            env=env,
            config=UserGymAdapterConfig(
                benchmark_name=benchmark_name,
                action_schema=action_schema,
            ),
        )

    @property
    def episode(self) -> UserGymEpisodeRecord:
        if self._episode is None:
            raise RuntimeError("No active episode. Call reset() first.")
        return self._episode

    def reset(self, seed: int | None = None) -> tuple[str, UserGymEpisodeRecord]:
        observation, info = self.env.reset(seed=seed)
        info = dict(info)

        benchmark_name = self.config.benchmark_name
        episode_id = f"{normalize_benchmark_name(benchmark_name)}-{int(time.time())}-{uuid.uuid4().hex[:8]}"
        task_id = _extract_task_id(info)
        valid_actions = benchmark_valid_actions(benchmark_name)

        self._current_observation = observation
        self._current_info = info
        initial_state_text = self._serialize_state(observation, info, history_steps=[])
        self._episode = UserGymEpisodeRecord(
            benchmark_name=benchmark_name,
            episode_id=episode_id,
            task_id=task_id,
            initial_state_text=initial_state_text,
            reset_observation=observation,
            reset_info=info,
            valid_action_types=valid_actions,
        )
        return initial_state_text, self._episode

    def step(self, action_text: str) -> UserGymStepRecord:
        if self._episode is None or self._current_observation is None or self._current_info is None:
            raise RuntimeError("No active episode. Call reset() before step().")

        state_text = self._serialize_state(
            self._current_observation,
            self._current_info,
            history_steps=self._episode.steps,
        )
        parsed_action = self.config.action_schema.parse(action_text)
        next_observation, reward, terminated, truncated, next_info = self.env.step(action_text)
        next_info = dict(next_info)

        observation_text = _extract_feedback(next_observation)
        next_valid_actions = benchmark_valid_actions(self.config.benchmark_name)
        next_state_text = self._serialize_state(
            next_observation,
            next_info,
            history_steps=self._episode.steps,
            pending_action_text=parsed_action.normalized_text,
            pending_observation_text=observation_text,
        )

        step_record = UserGymStepRecord(
            benchmark_name=self.config.benchmark_name,
            episode_id=self._episode.episode_id,
            task_id=self._episode.task_id or _extract_task_id(next_info),
            turn_index=len(self._episode.steps),
            state_text=state_text,
            action_text=parsed_action.normalized_text,
            action_payload_text=parsed_action.payload_text,
            parsed_action=parsed_action,
            observation_text=observation_text,
            next_state_text=next_state_text,
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
            done=bool(terminated or truncated),
            valid_action_types=self._episode.valid_action_types,
            next_valid_action_types=next_valid_actions,
            info=next_info,
        )

        self._episode.steps.append(step_record)
        self._current_observation = next_observation
        self._current_info = next_info
        return step_record

    def rollout_episode(self, policy: RolloutPolicy, seed: int | None = None) -> UserGymEpisodeRecord:
        self.reset(seed=seed)
        while True:
            state_text = self._serialize_state(
                self._current_observation,
                self._current_info,
                history_steps=self.episode.steps,
            )
            action_text = policy(state_text, self.episode.valid_action_types, self.episode)
            step_record = self.step(action_text)
            if step_record.done:
                break
        return self.episode

    def close(self) -> None:
        if hasattr(self.env, "close"):
            self.env.close()

    def _serialize_state(
        self,
        observation: Any,
        info: dict[str, Any],
        history_steps: list[UserGymStepRecord],
        pending_action_text: str | None = None,
        pending_observation_text: str | None = None,
    ) -> str:
        task_id = _extract_task_id(info) or (self._episode.task_id if self._episode is not None else None)
        valid_actions = ", ".join(action.value for action in benchmark_valid_actions(self.config.benchmark_name))
        feedback = _extract_feedback(observation)
        turn_index = len(history_steps)
        if pending_action_text is not None or pending_observation_text is not None:
            turn_index += 1

        sections = [
            ("Benchmark", self.config.benchmark_name),
            ("TaskId", task_id or "unknown"),
            ("TurnIndex", str(turn_index)),
            ("ValidActions", valid_actions),
            ("Observation", feedback),
        ]

        remaining_fields = _remaining_observation_fields(observation)
        if self.config.include_observation_fields and remaining_fields:
            sections.append(("ObservationFields", _dump_compact(remaining_fields)))

        info_subset = _render_info_subset(info)
        if self.config.include_info_subset and info_subset:
            sections.append(("Info", _dump_compact(info_subset)))

        if self.config.include_history:
            history_lines = self._render_history(history_steps)
            if pending_action_text is not None:
                history_lines.append(
                    f"Turn {len(history_steps)} assistant {pending_action_text}"
                )
            if pending_observation_text is not None:
                history_lines.append(
                    f"Turn {len(history_steps)} env {pending_observation_text}"
                )
            sections.append(("History", "\n".join(history_lines) if history_lines else "<empty>"))

        return "\n\n".join(f"[{title}]\n{content}" for title, content in sections)

    @staticmethod
    def _render_history(history_steps: list[UserGymStepRecord]) -> list[str]:
        lines: list[str] = []
        for step in history_steps:
            lines.append(f"Turn {step.turn_index} assistant {step.action_text}")
            lines.append(f"Turn {step.turn_index} env {step.observation_text}")
        return lines
