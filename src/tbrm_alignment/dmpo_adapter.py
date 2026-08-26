"""Adapters for DMPO ReAct trajectories.

The DMPO repository stores expert and preference trajectories as FastChat-style
conversation lists. This module converts those conversations into the generic
offline stochastic-TBRM trajectory JSONL format.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
from typing import Any, Iterable

from .action_schema import (
    MacroAction,
    benchmark_action_schema,
    benchmark_valid_actions,
)
from .dmpo_state_features import (
    _entity_matches_any,
    augment_dmpo_state_text,
    alfworld_facts,
    available_dmpo_macro_actions,
    candidate_conditioned_dmpo_state_text,
    canonical_dmpo_history,
    scienceworld_facts,
)
from .stochastic_tbrm import TrajectoryExample, TurnTransition


_ACTION_RE = re.compile(r"Action\s*:\s*(?P<action>.*)", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class DMPODatasetConfig:
    benchmark_name: str
    data_file: str
    source_format: str = "auto"
    default_label: float | None = None
    chosen_label: float = 1.0
    rejected_label: float = 0.0
    success_threshold: float = 0.5
    max_trajectories: int | None = None
    shuffle_seed: int | None = None
    skip_unknown_actions: bool = False
    state_features: tuple[str, ...] = ()
    mask_unavailable_actions: bool = False
    candidate_conditioned_q: bool = False
    history_window_messages: int | None = None


def dmpo_config_from_dict(data: dict[str, Any]) -> DMPODatasetConfig:
    benchmark_name = str(
        data.get("benchmark_name")
        or data.get("benchmark")
        or data.get("task")
        or data.get("name", "")
    )
    if benchmark_name.lower().replace("-", "_") in {"dmpo_react", "dmpo"}:
        benchmark_name = str(data.get("task") or data.get("benchmark_name") or "")
    if not benchmark_name:
        raise ValueError("DMPO dataset config requires benchmark_name or task.")

    default_label = data.get("default_label")
    return DMPODatasetConfig(
        benchmark_name=benchmark_name,
        data_file=str(data["data_file"]),
        source_format=str(data.get("source_format", "auto")),
        default_label=None if default_label is None else float(default_label),
        chosen_label=float(data.get("chosen_label", 1.0)),
        rejected_label=float(data.get("rejected_label", 0.0)),
        success_threshold=float(data.get("success_threshold", 0.5)),
        max_trajectories=_optional_int(data.get("max_trajectories")),
        shuffle_seed=_optional_int(data.get("shuffle_seed")),
        skip_unknown_actions=bool(data.get("skip_unknown_actions", False)),
        state_features=_parse_feature_tuple(data.get("state_features")),
        mask_unavailable_actions=bool(data.get("mask_unavailable_actions", False)),
        candidate_conditioned_q=bool(data.get("candidate_conditioned_q", False)),
        history_window_messages=_optional_int(data.get("history_window_messages")),
    )


def load_dmpo_react_trajectories(config: DMPODatasetConfig) -> list[TrajectoryExample]:
    data_path = Path(config.data_file).expanduser()
    with data_path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON list in {data_path}.")

    source_format = _infer_source_format(records, config.source_format)
    if source_format == "sft":
        trajectories = _trajectories_from_sft_records(records, config)
    elif source_format == "preference":
        trajectories = _trajectories_from_preference_records(records, config)
    else:
        raise ValueError(f"Unsupported DMPO source_format '{config.source_format}'.")

    if config.shuffle_seed is not None:
        random.Random(config.shuffle_seed).shuffle(trajectories)
    if config.max_trajectories is not None:
        trajectories = trajectories[: config.max_trajectories]
    return trajectories


def _trajectories_from_sft_records(
    records: Iterable[dict[str, Any]],
    config: DMPODatasetConfig,
) -> list[TrajectoryExample]:
    trajectories: list[TrajectoryExample] = []
    for index, record in enumerate(records):
        conversations = record.get("conversations")
        if not isinstance(conversations, list):
            raise ValueError(f"DMPO SFT record {index} has no conversations list.")
        label = _record_label(record, config)
        task_id = _task_id(record, index)
        trajectories.append(
            _trajectory_from_conversations(
                conversations,
                config=config,
                episode_id=f"{_normalized_benchmark(config.benchmark_name)}-{task_id}",
                task_id=task_id,
                label=label,
                source="sft",
                source_metadata={
                    "source_record_id": record.get("id"),
                    "source_game_file": record.get("game_file"),
                },
            )
        )
    return trajectories


def _trajectories_from_preference_records(
    records: Iterable[dict[str, Any]],
    config: DMPODatasetConfig,
) -> list[TrajectoryExample]:
    trajectories: list[TrajectoryExample] = []
    for index, record in enumerate(records):
        prompt = record.get("prompt")
        chosen = record.get("chosen")
        rejected = record.get("rejected")
        if not all(isinstance(item, list) for item in (prompt, chosen, rejected)):
            raise ValueError(
                f"DMPO preference record {index} must contain prompt/chosen/rejected lists."
            )
        task_id = _task_id(record, index)
        base_episode_id = f"{_normalized_benchmark(config.benchmark_name)}-{task_id}"
        trajectories.append(
            _trajectory_from_conversations(
                [*prompt, *chosen],
                config=config,
                episode_id=f"{base_episode_id}-chosen",
                task_id=task_id,
                label=config.chosen_label,
                source="preference_chosen",
                source_metadata=None,
            )
        )
        trajectories.append(
            _trajectory_from_conversations(
                [*prompt, *rejected],
                config=config,
                episode_id=f"{base_episode_id}-rejected",
                task_id=task_id,
                label=config.rejected_label,
                source="preference_rejected",
                source_metadata=None,
            )
        )
    return trajectories


def _trajectory_from_conversations(
    conversations: list[dict[str, Any]],
    *,
    config: DMPODatasetConfig,
    episode_id: str,
    task_id: str,
    label: float,
    source: str,
    source_metadata: dict[str, Any] | None = None,
) -> TrajectoryExample:
    schema = benchmark_action_schema(config.benchmark_name)
    valid_actions = benchmark_valid_actions(config.benchmark_name)
    valid_ids = tuple(schema.action_id(action) for action in valid_actions)
    history: list[dict[str, str]] = []
    transitions: list[TurnTransition] = []

    for message_index, message in enumerate(conversations):
        role = _message_role(message)
        content = str(message.get("value", message.get("content", ""))).strip()
        if role == "user":
            history.append({"role": "user", "content": content})
            continue
        if role != "assistant":
            continue

        command = _extract_react_action(content)
        if command is None:
            history.append({"role": "assistant", "content": content})
            continue

        try:
            macro_action = infer_dmpo_macro_action(
                config.benchmark_name,
                command,
                history=history,
            )
        except ValueError:
            if config.skip_unknown_actions:
                history.append({"role": "assistant", "content": content})
                continue
            raise

        turn_index = len(transitions)
        state_text = _render_state(
            config.benchmark_name,
            task_id=task_id,
            turn_index=turn_index,
            valid_actions=valid_actions,
            history=history,
            state_features=config.state_features,
            history_window_messages=config.history_window_messages,
        )
        next_history = [*history, {"role": "assistant", "content": content}]
        done = True
        if message_index + 1 < len(conversations):
            next_message = conversations[message_index + 1]
            if _message_role(next_message) == "user":
                next_content = str(
                    next_message.get("value", next_message.get("content", ""))
                ).strip()
                next_history.append({"role": "user", "content": next_content})
                done = False

        next_state_text = _render_state(
            config.benchmark_name,
            task_id=task_id,
            turn_index=turn_index + 1,
            valid_actions=valid_actions,
            history=next_history,
            state_features=config.state_features,
            history_window_messages=config.history_window_messages,
        )
        transition_valid_actions = valid_actions
        next_valid_actions = valid_actions
        if config.mask_unavailable_actions:
            transition_valid_actions = available_dmpo_macro_actions(
                config.benchmark_name,
                history,
                valid_actions,
                include_actions=(macro_action,),
            )
            next_valid_actions = (
                ()
                if done
                else available_dmpo_macro_actions(
                    config.benchmark_name,
                    next_history,
                    valid_actions,
                )
            )
        if config.candidate_conditioned_q:
            state_text = candidate_conditioned_dmpo_state_text(
                state_text,
                macro_action=macro_action,
                action_text=command,
            )

        transitions.append(
            TurnTransition(
                benchmark_name=_display_benchmark(config.benchmark_name),
                episode_id=episode_id,
                task_id=task_id,
                turn_index=turn_index,
                state_text=state_text,
                next_state_text=next_state_text,
                action_type=macro_action,
                action_id=schema.action_id(macro_action),
                action_text=content,
                action_payload_text=command,
                valid_action_ids=tuple(schema.action_id(action) for action in transition_valid_actions),
                next_valid_action_ids=tuple(schema.action_id(action) for action in next_valid_actions),
                reward=float(label) if done else 0.0,
                done=done,
                metadata={
                    "command": command,
                    "source": source,
                    "message_index": message_index,
                    **{
                        key: value
                        for key, value in (source_metadata or {}).items()
                        if value is not None
                    },
                },
            )
        )
        history.append({"role": "assistant", "content": content})

    return TrajectoryExample(
        benchmark_name=_display_benchmark(config.benchmark_name),
        episode_id=episode_id,
        task_id=task_id,
        transitions=tuple(transitions),
        trajectory_label=float(label),
        total_reward=float(label),
        success=float(label) >= config.success_threshold,
    )


def infer_dmpo_macro_action(
    benchmark_name: str,
    command_text: str,
    *,
    history: list[dict[str, str]] | None = None,
) -> MacroAction:
    benchmark = _normalized_benchmark(benchmark_name)
    command = command_text.strip()
    lowered = re.sub(r"\s+", " ", command.lower())

    if benchmark == "webshop":
        if lowered.startswith("search["):
            return MacroAction.SEARCH
        if lowered.startswith("click["):
            payload = lowered.removeprefix("click[").rstrip("]").strip()
            if payload in {"buy now", "buy", "purchase"}:
                return MacroAction.BUY
            return MacroAction.CLICK

    if benchmark in {"scienceworld_phase", "sciworld_phase"}:
        base_action = infer_dmpo_macro_action("scienceworld", command_text)
        refined_action = _refined_scienceworld_macro_action(
            base_action,
            lowered,
            history or [],
        )
        return _phase_scienceworld_macro_action(refined_action)

    if benchmark in {"scienceworld_refined", "sciworld_refined"}:
        base_action = infer_dmpo_macro_action("scienceworld", command_text)
        return _refined_scienceworld_macro_action(
            base_action,
            lowered,
            history or [],
        )

    if benchmark in {"scienceworld", "sciworld"}:
        if lowered.isdigit():
            return MacroAction.SELECT
        return _prefix_action(
            lowered,
            (
                ("teleport to ", MacroAction.TELEPORT),
                ("focus on ", MacroAction.FOCUS),
                ("pick up ", MacroAction.PICK_UP),
                ("look around", MacroAction.LOOK),
                ("look at ", MacroAction.LOOK_AT),
                ("examine ", MacroAction.EXAMINE),
                ("activate ", MacroAction.ACTIVATE),
                ("deactivate ", MacroAction.DEACTIVATE),
                ("disconnect ", MacroAction.DISCONNECT),
                ("connect ", MacroAction.CONNECT),
                ("open ", MacroAction.OPEN),
                ("close ", MacroAction.CLOSE),
                ("use ", MacroAction.USE),
                ("read ", MacroAction.READ),
                ("move ", MacroAction.MOVE),
                ("take ", MacroAction.TAKE),
                ("put ", MacroAction.PUT),
                ("pour ", MacroAction.POUR),
                ("mix ", MacroAction.MIX),
                ("drop ", MacroAction.DROP),
                ("wait1", MacroAction.WAIT),
                ("wait", MacroAction.WAIT),
            ),
            benchmark_name=benchmark_name,
            command_text=command_text,
        )

    if benchmark == "alfworld_phase":
        base_action = infer_dmpo_macro_action("alfworld", command_text)
        refined_action = _refined_alfworld_macro_action(
            base_action,
            lowered,
            history or [],
        )
        return _phase_alfworld_macro_action(refined_action, history or [])

    if benchmark == "alfworld_refined":
        base_action = infer_dmpo_macro_action("alfworld", command_text)
        return _refined_alfworld_macro_action(
            base_action,
            lowered,
            history or [],
        )

    if benchmark == "alfworld":
        return _prefix_action(
            lowered,
            (
                ("go to ", MacroAction.GO_TO),
                ("go back ", MacroAction.GO_TO),
                ("turn on ", MacroAction.TOGGLE),
                ("turn off ", MacroAction.TOGGLE),
                ("take ", MacroAction.TAKE),
                ("put ", MacroAction.PUT),
                ("open ", MacroAction.OPEN),
                ("close ", MacroAction.CLOSE),
                ("toggle ", MacroAction.TOGGLE),
                ("clean ", MacroAction.CLEAN),
                ("heat ", MacroAction.HEAT),
                ("cool ", MacroAction.COOL),
                ("use ", MacroAction.USE),
                ("examine ", MacroAction.EXAMINE),
                ("quickly scan", MacroAction.LOOK),
                ("look", MacroAction.LOOK),
                ("inventory", MacroAction.INVENTORY),
                ("think ", MacroAction.THINK),
                ("brainstorm ", MacroAction.THINK),
            ),
            benchmark_name=benchmark_name,
            command_text=command_text,
        )

    raise ValueError(f"Unsupported DMPO benchmark '{benchmark_name}'.")


def _phase_scienceworld_macro_action(refined_action: MacroAction) -> MacroAction:
    if refined_action in {
        MacroAction.LOOK_AROUND,
        MacroAction.TELEPORT_GOAL,
        MacroAction.TELEPORT_EXPLORE,
        MacroAction.OPEN,
        MacroAction.CLOSE,
    }:
        return MacroAction.SW_EXPLORE
    if refined_action in {
        MacroAction.FOCUS_TARGET,
        MacroAction.LOOK_AT_TARGET,
        MacroAction.EXAMINE_TARGET,
        MacroAction.READ_TARGET,
        MacroAction.LOOK_AT,
        MacroAction.EXAMINE,
        MacroAction.READ,
        MacroAction.FOCUS,
        MacroAction.LOOK,
    }:
        return MacroAction.SW_TARGET
    if refined_action in {
        MacroAction.PICK_UP_TARGET,
        MacroAction.PICK_UP_TOOL,
        MacroAction.PICK_UP,
        MacroAction.TAKE,
    }:
        return MacroAction.SW_COLLECT
    if refined_action in {
        MacroAction.PLACE_TARGET,
        MacroAction.PUT,
        MacroAction.MOVE,
        MacroAction.DROP,
    }:
        return MacroAction.SW_PLACE
    return MacroAction.SW_OPERATE


def _phase_alfworld_macro_action(
    refined_action: MacroAction,
    history: list[dict[str, str]],
) -> MacroAction:
    facts = alfworld_facts(history)
    target_held = _entity_matches_any(" ".join(facts.held_objects), facts.target_objects)
    pending_transformations = tuple(
        item
        for item in facts.required_transformations
        if item not in facts.completed_transformations
    )
    if refined_action == MacroAction.GO_TO_SEARCH:
        return MacroAction.AW_SEARCH
    if refined_action == MacroAction.OPEN_CURRENT:
        if target_held:
            return (
                MacroAction.AW_TRANSFORM
                if pending_transformations
                else MacroAction.AW_PLACE
            )
        current = facts.current_receptacle
        if current and _entity_matches_any(current, facts.target_object_locations):
            return MacroAction.AW_RETRIEVE
        return MacroAction.AW_SEARCH
    if refined_action in {MacroAction.GO_TO_OBJECT, MacroAction.TAKE_TARGET}:
        return MacroAction.AW_RETRIEVE
    if refined_action == MacroAction.GO_TO_TARGET:
        # A receptacle can share the task's destination type before the target
        # object has ever been found.  Navigating among those receptacles is
        # still search, not placement; otherwise expert search detours teach
        # the phase critic to place while it has nothing to place.
        if not target_held and not facts.target_object_locations:
            return MacroAction.AW_SEARCH
        return MacroAction.AW_TRANSFORM if target_held and pending_transformations else MacroAction.AW_PLACE
    if refined_action in {MacroAction.PUT_TARGET, MacroAction.PUT}:
        return MacroAction.AW_PLACE
    if refined_action in {
        MacroAction.CLEAN_TARGET,
        MacroAction.HEAT_TARGET,
        MacroAction.COOL_TARGET,
        MacroAction.TOGGLE_TARGET,
        MacroAction.CLEAN,
        MacroAction.HEAT,
        MacroAction.COOL,
        MacroAction.TOGGLE,
        MacroAction.USE,
    }:
        return MacroAction.AW_TRANSFORM
    if (
        refined_action in {MacroAction.LOOK, MacroAction.LOOK_AT, MacroAction.EXAMINE}
        and target_held
        and "toggle" in facts.required_transformations
    ):
        return MacroAction.AW_TRANSFORM
    if refined_action in {MacroAction.GO_TO, MacroAction.OPEN, MacroAction.TAKE}:
        return MacroAction.AW_RETRIEVE
    return MacroAction.AW_RECOVER


def _refined_alfworld_macro_action(
    base_action: MacroAction,
    lowered_command: str,
    history: list[dict[str, str]],
) -> MacroAction:
    facts = alfworld_facts(history)
    if base_action == MacroAction.GO_TO:
        destination = _payload_after_prefix(lowered_command, ("go to ", "go back "))
        if destination and _entity_matches_any(destination, facts.target_object_locations):
            return MacroAction.GO_TO_OBJECT
        if destination and (
            _entity_matches_any(destination, facts.target_receptacles)
            or _entity_matches_any(destination, facts.empty_receptacles)
        ):
            return MacroAction.GO_TO_TARGET
        if _entity_matches_any(" ".join(facts.held_objects), facts.target_objects):
            return MacroAction.GO_TO_TARGET
        return MacroAction.GO_TO_SEARCH
    if base_action == MacroAction.OPEN:
        return MacroAction.OPEN_CURRENT
    if base_action == MacroAction.TAKE:
        obj = _payload_before_separator(
            _payload_after_prefix(lowered_command, ("take ",)),
            (" from ",),
        )
        return MacroAction.TAKE_TARGET if _entity_matches_any(obj, facts.target_objects) else MacroAction.TAKE_TARGET
    if base_action == MacroAction.PUT:
        obj = _payload_before_separator(
            _payload_after_prefix(lowered_command, ("put ",)),
            (" in/on ", " into ", " in ", " on "),
        )
        if _entity_matches_any(obj, facts.target_objects) or _entity_matches_any(
            " ".join(facts.held_objects),
            facts.target_objects,
        ):
            return MacroAction.PUT_TARGET
        return MacroAction.PUT_TARGET
    if base_action == MacroAction.CLEAN:
        return MacroAction.CLEAN_TARGET
    if base_action == MacroAction.HEAT:
        return MacroAction.HEAT_TARGET
    if base_action == MacroAction.COOL:
        return MacroAction.COOL_TARGET
    if base_action == MacroAction.TOGGLE:
        return MacroAction.TOGGLE_TARGET
    return base_action


def _refined_scienceworld_macro_action(
    base_action: MacroAction,
    lowered_command: str,
    history: list[dict[str, str]],
) -> MacroAction:
    facts = scienceworld_facts(history)
    if base_action == MacroAction.LOOK:
        return MacroAction.LOOK_AROUND
    if base_action == MacroAction.TELEPORT:
        destination = _payload_after_prefix(lowered_command, ("teleport to ",))
        if destination and _entity_matches_any(destination, (facts.goal_room,)):
            return MacroAction.TELEPORT_GOAL
        return MacroAction.TELEPORT_EXPLORE
    if base_action == MacroAction.FOCUS:
        return MacroAction.FOCUS_TARGET
    if base_action == MacroAction.PICK_UP:
        obj = _payload_after_prefix(lowered_command, ("pick up ",))
        if _entity_matches_any(obj, facts.target_objects):
            return MacroAction.PICK_UP_TARGET
        return MacroAction.PICK_UP_TOOL
    if base_action == MacroAction.LOOK_AT:
        obj = _payload_after_prefix(lowered_command, ("look at ",))
        return (
            MacroAction.LOOK_AT_TARGET
            if _entity_matches_any(obj, (*facts.target_objects, *facts.target_containers))
            else base_action
        )
    if base_action == MacroAction.EXAMINE:
        obj = _payload_after_prefix(lowered_command, ("examine ",))
        return (
            MacroAction.EXAMINE_TARGET
            if _entity_matches_any(obj, (*facts.target_objects, *facts.target_containers))
            else base_action
        )
    if base_action == MacroAction.READ:
        obj = _payload_after_prefix(lowered_command, ("read ",))
        return MacroAction.READ_TARGET if _entity_matches_any(obj, facts.target_objects) else base_action
    if base_action in {MacroAction.PUT, MacroAction.MOVE}:
        payload = _payload_after_prefix(lowered_command, ("put ", "move "))
        if _entity_matches_any(payload, (*facts.target_objects, *facts.target_containers)):
            return MacroAction.PLACE_TARGET
        if _entity_matches_any(" ".join(facts.held_objects), facts.target_objects):
            return MacroAction.PLACE_TARGET
        return base_action
    if base_action == MacroAction.USE:
        payload = _payload_after_prefix(lowered_command, ("use ",))
        if _entity_matches_any(payload, (*facts.target_objects, *facts.held_objects)):
            return MacroAction.USE_TOOL_ON_TARGET
        return base_action
    return base_action


def _payload_after_prefix(text: str, prefixes: tuple[str, ...]) -> str:
    for prefix in prefixes:
        if text.startswith(prefix):
            return text.removeprefix(prefix).strip()
    return text.strip()


def _payload_before_separator(text: str, separators: tuple[str, ...]) -> str:
    for separator in separators:
        if separator in text:
            return text.split(separator, 1)[0].strip()
    return text.strip()


def _prefix_action(
    lowered_command: str,
    rules: tuple[tuple[str, MacroAction], ...],
    *,
    benchmark_name: str,
    command_text: str,
) -> MacroAction:
    for prefix, action in rules:
        if lowered_command == prefix.strip() or lowered_command.startswith(prefix):
            return action
    raise ValueError(
        f"Could not infer macro action for {benchmark_name} command: {command_text!r}"
    )


def _render_state(
    benchmark_name: str,
    *,
    task_id: str,
    turn_index: int,
    valid_actions: Iterable[MacroAction],
    history: list[dict[str, str]],
    state_features: Iterable[str] = (),
    history_window_messages: int | None = None,
) -> str:
    canonical_history = canonical_dmpo_history(history)
    rendered_history = canonical_dmpo_history(
        history,
        recent_messages=history_window_messages,
    )
    history_text = "\n\n".join(
        f"{item['role'].upper()}:\n{item['content']}" for item in rendered_history
    )
    sections = [
        ("Benchmark", _display_benchmark(benchmark_name)),
        ("TaskId", task_id),
        ("TurnIndex", str(turn_index)),
        ("ValidActions", ", ".join(action.value for action in valid_actions)),
        ("History", history_text if history_text else "<empty>"),
    ]
    state_text = "\n\n".join(f"[{title}]\n{content}" for title, content in sections)
    if state_features:
        return augment_dmpo_state_text(
            benchmark_name,
            state_text,
            features=state_features,
            history=canonical_history,
        )
    return state_text


def _extract_react_action(text: str) -> str | None:
    match = _ACTION_RE.search(text)
    if match is None:
        return None
    action = match.group("action").strip()
    if not action:
        return None
    return next((line.strip() for line in action.splitlines() if line.strip()), None)


def _record_label(record: dict[str, Any], config: DMPODatasetConfig) -> float:
    if "reward" in record and record["reward"] is not None:
        return float(record["reward"])
    if config.default_label is not None:
        return float(config.default_label)
    benchmark = _normalized_benchmark(config.benchmark_name)
    if benchmark in {"scienceworld", "sciworld", "alfworld"}:
        return 1.0
    return 0.0


def _message_role(message: dict[str, Any]) -> str:
    role = str(message.get("role", message.get("from", ""))).strip().lower()
    if role in {"human", "user"}:
        return "user"
    if role in {"gpt", "assistant"}:
        return "assistant"
    return role


def _task_id(record: dict[str, Any], index: int) -> str:
    if "id" in record:
        return str(record["id"])
    if "game_file" in record:
        return Path(str(record["game_file"])).name
    return str(index)


def _infer_source_format(records: list[Any], source_format: str) -> str:
    normalized = source_format.strip().lower().replace("-", "_")
    if normalized != "auto":
        return normalized
    if not records:
        return "sft"
    first = records[0]
    if isinstance(first, dict) and {"prompt", "chosen", "rejected"} <= set(first):
        return "preference"
    return "sft"


def _normalized_benchmark(name: str) -> str:
    normalized = name.strip().lower().replace("-", "_")
    aliases = {
        "web_shop": "webshop",
        "dmpo_webshop": "webshop",
        "science_world": "scienceworld",
        "sciworld": "sciworld",
        "dmpo_scienceworld": "scienceworld",
        "dmpo_sciworld": "sciworld",
        "scienceworldrefined": "scienceworld_refined",
        "scienceworld_refined": "scienceworld_refined",
        "sciworldrefined": "sciworld_refined",
        "sciworld_refined": "sciworld_refined",
        "dmpo_scienceworld_refined": "scienceworld_refined",
        "dmpo_sciworld_refined": "sciworld_refined",
        "scienceworldphase": "scienceworld_phase",
        "scienceworld_phase": "scienceworld_phase",
        "sciworldphase": "sciworld_phase",
        "sciworld_phase": "sciworld_phase",
        "dmpo_scienceworld_phase": "scienceworld_phase",
        "dmpo_sciworld_phase": "sciworld_phase",
        "alf_world": "alfworld",
        "dmpo_alfworld": "alfworld",
        "alfworldrefined": "alfworld_refined",
        "alfworld_refined": "alfworld_refined",
        "dmpo_alfworld_refined": "alfworld_refined",
        "alfworldphase": "alfworld_phase",
        "alfworld_phase": "alfworld_phase",
        "dmpo_alfworld_phase": "alfworld_phase",
    }
    return aliases.get(normalized, normalized)


def _display_benchmark(name: str) -> str:
    normalized = _normalized_benchmark(name)
    if normalized == "webshop":
        return "WebShop"
    if normalized in {"scienceworld", "sciworld"}:
        return "ScienceWorld"
    if normalized in {"scienceworld_refined", "sciworld_refined"}:
        return "ScienceWorldRefined"
    if normalized in {"scienceworld_phase", "sciworld_phase"}:
        return "ScienceWorldPhase"
    if normalized == "alfworld":
        return "ALFWorld"
    if normalized == "alfworld_refined":
        return "ALFWorldRefined"
    if normalized == "alfworld_phase":
        return "ALFWorldPhase"
    return name


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    return int(text)


def _parse_feature_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        values = value.split(",")
    elif isinstance(value, Iterable):
        values = value
    else:
        values = (value,)
    return tuple(str(item).strip() for item in values if str(item).strip())
