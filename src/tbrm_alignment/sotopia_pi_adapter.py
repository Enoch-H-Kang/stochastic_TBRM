"""SOTOPIA-PI to stochastic-TBRM offline trajectory conversion."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
from typing import Any, Iterable, Iterator

from .action_schema import MacroAction, UNIVERSAL_ACTION_ORDER
from .stochastic_tbrm import TrajectoryExample, TurnTransition


SOTOPIA_PI_BENCHMARK_NAME = "SOTOPIA-PI"


@dataclass(frozen=True)
class SotopiaPiDatasetConfig:
    repo_id: str = "cmu-lti/sotopia-pi"
    filename: str = "sotopia_pi_episodes.jsonl"
    data_file: str | None = None
    revision: str | None = None
    agent_role: str = "both"
    label_metric: str = "goal_relationship"
    normalize_labels: bool = True
    include_finish_action: bool = True
    macro_action_space: str = "binary"
    max_episodes: int | None = None
    max_trajectories: int | None = None
    min_transitions: int = 1
    shuffle_seed: int | None = None
    success_goal_threshold: float = 7.0


@dataclass(frozen=True)
class SotopiaPiDialogueEvent:
    speaker: str
    action_type: MacroAction
    payload_text: str
    raw_text: str
    event_index: int


def sotopia_pi_config_from_dict(config: dict[str, Any] | None) -> SotopiaPiDatasetConfig:
    data = dict(config or {})
    return SotopiaPiDatasetConfig(
        repo_id=str(data.get("repo_id", SotopiaPiDatasetConfig.repo_id)),
        filename=str(data.get("filename", SotopiaPiDatasetConfig.filename)),
        data_file=data.get("data_file"),
        revision=data.get("revision"),
        agent_role=str(data.get("agent_role", "both")),
        label_metric=str(data.get("label_metric", "goal_relationship")),
        normalize_labels=bool(data.get("normalize_labels", True)),
        include_finish_action=bool(data.get("include_finish_action", True)),
        macro_action_space=str(data.get("macro_action_space", "binary")),
        max_episodes=_optional_int(data.get("max_episodes")),
        max_trajectories=_optional_int(data.get("max_trajectories")),
        min_transitions=int(data.get("min_transitions", 1)),
        shuffle_seed=_optional_int(data.get("shuffle_seed")),
        success_goal_threshold=float(data.get("success_goal_threshold", 7.0)),
    )


def resolve_sotopia_pi_data_file(config: SotopiaPiDatasetConfig) -> Path:
    if config.data_file:
        data_path = Path(config.data_file).expanduser()
        if not data_path.exists():
            raise FileNotFoundError(f"SOTOPIA-PI data_file not found: {data_path}")
        return data_path

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - dependency message only
        raise ImportError(
            "huggingface_hub is required to download cmu-lti/sotopia-pi. "
            "Install requirements.txt or set dataset.data_file to a local JSONL file."
        ) from exc

    return Path(
        hf_hub_download(
            repo_id=config.repo_id,
            filename=config.filename,
            repo_type="dataset",
            revision=config.revision,
        )
    )


def load_sotopia_pi_trajectories(
    config: SotopiaPiDatasetConfig,
) -> list[TrajectoryExample]:
    data_path = resolve_sotopia_pi_data_file(config)
    trajectories: list[TrajectoryExample] = []

    for episode_index, episode in enumerate(_iter_jsonl(data_path)):
        if config.max_episodes is not None and episode_index >= config.max_episodes:
            break
        trajectories.extend(trajectories_from_sotopia_pi_episode(episode, config))

    if config.shuffle_seed is not None:
        random.Random(config.shuffle_seed).shuffle(trajectories)
    if config.max_trajectories is not None:
        trajectories = trajectories[: config.max_trajectories]
    return trajectories


def trajectories_from_sotopia_pi_episode(
    episode: dict[str, Any],
    config: SotopiaPiDatasetConfig,
) -> list[TrajectoryExample]:
    agent_names = list((episode.get("agents_background") or {}).keys())
    if len(agent_names) < 2:
        return []

    events = _extract_dialogue_events(episode, agent_names)
    if not events:
        return []

    reward_entries = _reward_entries_by_agent(episode, agent_names)
    target_agents = _select_target_agents(agent_names, config.agent_role)
    trajectories: list[TrajectoryExample] = []

    for agent_name in target_agents:
        if agent_name not in reward_entries:
            continue
        trajectory_label, metrics = _trajectory_label(
            reward_entries[agent_name],
            metric=config.label_metric,
            normalize=config.normalize_labels,
        )
        transitions = _agent_transitions(
            episode=episode,
            events=events,
            target_agent=agent_name,
            trajectory_label=trajectory_label,
            include_finish_action=config.include_finish_action,
            macro_action_space=config.macro_action_space,
        )
        if len(transitions) < config.min_transitions:
            continue

        success = float(metrics.get("goal", trajectory_label)) >= config.success_goal_threshold
        trajectories.append(
            TrajectoryExample(
                benchmark_name=SOTOPIA_PI_BENCHMARK_NAME,
                episode_id=f"{episode.get('episode_id', 'unknown')}::{agent_name}",
                task_id=_optional_str(episode.get("environment_id") or episode.get("codename")),
                transitions=tuple(transitions),
                trajectory_label=float(trajectory_label),
                total_reward=float(trajectory_label),
                success=success,
            )
        )

    return trajectories


def summarize_sotopia_trajectories(
    trajectories: Iterable[TrajectoryExample],
) -> dict[str, Any]:
    trajectories = list(trajectories)
    action_counts: Counter[str] = Counter()
    transition_count = 0
    for trajectory in trajectories:
        transition_count += len(trajectory.transitions)
        action_counts.update(
            transition.action_type.value
            for transition in trajectory.transitions
        )

    if not trajectories:
        return {
            "trajectories": 0,
            "transitions": 0,
            "avg_label": 0.0,
            "success_rate": 0.0,
            "action_counts": {},
        }

    return {
        "trajectories": len(trajectories),
        "transitions": transition_count,
        "avg_label": sum(item.trajectory_label for item in trajectories)
        / len(trajectories),
        "success_rate": sum(1 for item in trajectories if item.success)
        / len(trajectories),
        "action_counts": dict(sorted(action_counts.items())),
    }


def _valid_macro_actions(
    macro_action_space: str,
    *,
    include_finish_action: bool,
) -> tuple[MacroAction, ...]:
    normalized = macro_action_space.strip().lower().replace("-", "_")
    if normalized in {"sdpo", "sdpo_three", "speak_action_leave"}:
        actions = (MacroAction.SPEAK, MacroAction.ACTION, MacroAction.LEAVE)
    elif normalized in {"sotopia", "sotopia_full", "full"}:
        actions = (
            MacroAction.NONE,
            MacroAction.SPEAK,
            MacroAction.NON_VERBAL,
            MacroAction.ACTION,
            MacroAction.LEAVE,
        )
    elif normalized in {"binary", "legacy", "continue_leave"}:
        actions = (MacroAction.ACTION, MacroAction.FINISH)
    else:
        raise ValueError(
            "Unsupported SOTOPIA macro_action_space "
            f"'{macro_action_space}'. Expected binary, sdpo, or sotopia_full."
        )

    if include_finish_action:
        return actions
    return tuple(
        action
        for action in actions
        if action not in {MacroAction.FINISH, MacroAction.LEAVE}
    )


def _map_event_action(
    native_action: MacroAction,
    valid_actions: tuple[MacroAction, ...],
) -> MacroAction | None:
    valid = set(valid_actions)
    if native_action in valid:
        return native_action

    if valid.issubset({MacroAction.ACTION, MacroAction.FINISH}):
        if native_action in {MacroAction.FINISH, MacroAction.LEAVE}:
            return MacroAction.FINISH if MacroAction.FINISH in valid else None
        if native_action == MacroAction.NONE:
            return None
        return MacroAction.ACTION if MacroAction.ACTION in valid else None

    if valid.issubset({MacroAction.SPEAK, MacroAction.ACTION, MacroAction.LEAVE}):
        if native_action in {MacroAction.FINISH, MacroAction.LEAVE}:
            return MacroAction.LEAVE if MacroAction.LEAVE in valid else None
        if native_action == MacroAction.NON_VERBAL:
            return MacroAction.ACTION if MacroAction.ACTION in valid else None
        if native_action == MacroAction.NONE:
            return None
        return native_action if native_action in valid else None

    if native_action == MacroAction.FINISH and MacroAction.LEAVE in valid:
        return MacroAction.LEAVE
    if native_action == MacroAction.LEAVE and MacroAction.FINISH in valid:
        return MacroAction.FINISH
    return None


def _agent_transitions(
    *,
    episode: dict[str, Any],
    events: list[SotopiaPiDialogueEvent],
    target_agent: str,
    trajectory_label: float,
    include_finish_action: bool,
    macro_action_space: str,
) -> list[TurnTransition]:
    valid_actions = _valid_macro_actions(
        macro_action_space,
        include_finish_action=include_finish_action,
    )
    valid_action_ids = tuple(UNIVERSAL_ACTION_ORDER.index(action) for action in valid_actions)
    transitions: list[TurnTransition] = []

    mapped_events = [
        (index, event, _map_event_action(event.action_type, valid_actions))
        for index, event in enumerate(events)
        if event.speaker == target_agent
    ]
    target_positions = [
        (index, event, action)
        for index, event, action in mapped_events
        if action is not None
    ]
    if not target_positions:
        return transitions

    for target_turn_index, (event_position, event, action_type) in enumerate(target_positions):
        next_target_position = (
            target_positions[target_turn_index + 1][0]
            if target_turn_index + 1 < len(target_positions)
            else len(events)
        )
        done = (
            action_type in {MacroAction.FINISH, MacroAction.LEAVE}
            or target_turn_index == len(target_positions) - 1
        )
        state_history = events[:event_position]
        next_state_history = events[:next_target_position]
        state_text = _serialize_sotopia_state(
            episode=episode,
            target_agent=target_agent,
            history=state_history,
            turn_index=target_turn_index,
            valid_actions=valid_actions,
            done=False,
        )
        next_state_text = _serialize_sotopia_state(
            episode=episode,
            target_agent=target_agent,
            history=next_state_history,
            turn_index=target_turn_index + 1,
            valid_actions=valid_actions,
            done=done,
        )

        action_text = _format_action_text(action_type, event.payload_text)
        transitions.append(
            TurnTransition(
                benchmark_name=SOTOPIA_PI_BENCHMARK_NAME,
                episode_id=str(episode.get("episode_id", "unknown")),
                task_id=_optional_str(episode.get("environment_id") or episode.get("codename")),
                turn_index=target_turn_index,
                state_text=state_text,
                next_state_text=next_state_text,
                action_type=action_type,
                action_id=UNIVERSAL_ACTION_ORDER.index(action_type),
                action_text=action_text,
                action_payload_text=event.payload_text,
                valid_action_ids=valid_action_ids,
                next_valid_action_ids=valid_action_ids,
                reward=float(trajectory_label if done else 0.0),
                done=done,
                metadata={
                    "source": "cmu-lti/sotopia-pi",
                    "controlled_agent": target_agent,
                    "event_index": event.event_index,
                    "native_action_type": event.action_type.value,
                    "codename": episode.get("codename"),
                    "scenario": episode.get("scenario"),
                },
            )
        )

    return transitions


def _serialize_sotopia_state(
    *,
    episode: dict[str, Any],
    target_agent: str,
    history: list[SotopiaPiDialogueEvent],
    turn_index: int,
    valid_actions: tuple[MacroAction, ...],
    done: bool,
) -> str:
    agents_background = episode.get("agents_background") or {}
    social_goals = _normalize_social_goals(episode.get("social_goals"))
    counterpart_agents = [name for name in agents_background if name != target_agent]
    counterpart = counterpart_agents[0] if counterpart_agents else "unknown"
    history_text = _render_history(history)
    valid_actions_text = ", ".join(action.value for action in valid_actions)

    sections = [
        ("Benchmark", SOTOPIA_PI_BENCHMARK_NAME),
        ("EpisodeId", str(episode.get("episode_id", "unknown"))),
        ("TaskId", str(episode.get("environment_id") or episode.get("codename") or "unknown")),
        ("Codename", str(episode.get("codename", "unknown"))),
        ("TurnIndex", str(turn_index)),
        ("Done", str(done).lower()),
        ("ValidActions", valid_actions_text),
        ("ControlledAgent", target_agent),
        ("CounterpartAgent", counterpart),
        ("Scenario", str(episode.get("scenario", ""))),
        ("ControlledAgentBackground", str(agents_background.get(target_agent, ""))),
        ("CounterpartAgentBackground", str(agents_background.get(counterpart, ""))),
        ("ControlledGoal", str(social_goals.get(target_agent, "unknown"))),
        ("CounterpartGoal", str(social_goals.get(counterpart, "unknown"))),
        ("History", history_text),
    ]
    return "\n\n".join(f"[{title}]\n{content}" for title, content in sections)


def _extract_dialogue_events(
    episode: dict[str, Any],
    agent_names: list[str],
) -> list[SotopiaPiDialogueEvent]:
    raw_messages = episode.get("raw_messages")
    if raw_messages:
        events = _extract_events_from_raw_messages(raw_messages, set(agent_names))
        if events:
            return events
    return _extract_events_from_social_interactions(
        episode.get("social_interactions"),
        agent_names,
    )


def _extract_events_from_raw_messages(
    raw_messages: Any,
    agent_names: set[str],
) -> list[SotopiaPiDialogueEvent]:
    events: list[SotopiaPiDialogueEvent] = []
    if not isinstance(raw_messages, list):
        return events

    for event_index, raw_event in enumerate(raw_messages):
        if not isinstance(raw_event, list):
            continue
        for entry in raw_event:
            if not isinstance(entry, list) or len(entry) < 3:
                continue
            speaker, target, text = str(entry[0]), str(entry[1]), str(entry[2]).strip()
            if speaker not in agent_names or target != "Environment":
                continue
            if text == "did nothing":
                events.append(
                    SotopiaPiDialogueEvent(
                        speaker=speaker,
                        action_type=MacroAction.NONE,
                        payload_text="",
                        raw_text=text,
                        event_index=event_index,
                    )
                )
                continue
            if text == "left the conversation":
                events.append(
                    SotopiaPiDialogueEvent(
                        speaker=speaker,
                        action_type=MacroAction.LEAVE,
                        payload_text="",
                        raw_text=text,
                        event_index=event_index,
                    )
                )
                continue

            action_type = _infer_sotopia_action_type(text)
            payload_text = _clean_action_payload(text)
            events.append(
                SotopiaPiDialogueEvent(
                    speaker=speaker,
                    action_type=action_type,
                    payload_text=payload_text,
                    raw_text=text,
                    event_index=event_index,
                )
            )
    return events


def _extract_events_from_social_interactions(
    social_interactions: Any,
    agent_names: list[str],
) -> list[SotopiaPiDialogueEvent]:
    if isinstance(social_interactions, list):
        text = "\n\n".join(str(item) for item in social_interactions)
    elif isinstance(social_interactions, str):
        text = social_interactions
    else:
        return []

    events: list[SotopiaPiDialogueEvent] = []
    for event_index, block in enumerate(part.strip() for part in text.split("\n\n")):
        if not block:
            continue
        match = re.match(r"^(?P<speaker>.+?) said: \"(?P<payload>.*)\"$", block, re.DOTALL)
        if match is None:
            continue
        speaker = match.group("speaker")
        if speaker not in agent_names:
            continue
        payload_text = match.group("payload").strip()
        events.append(
            SotopiaPiDialogueEvent(
                speaker=speaker,
                action_type=MacroAction.SPEAK,
                payload_text=payload_text,
                raw_text=block,
                event_index=event_index,
            )
        )
    return events


def _reward_entries_by_agent(
    episode: dict[str, Any],
    agent_names: list[str],
) -> dict[str, Any]:
    rewards = episode.get("rewards") or episode.get("raw_rewards")
    if not isinstance(rewards, list):
        return {}
    return {
        agent_name: rewards[index]
        for index, agent_name in enumerate(agent_names)
        if index < len(rewards)
    }


def _trajectory_label(
    reward_entry: Any,
    *,
    metric: str,
    normalize: bool,
) -> tuple[float, dict[str, float]]:
    score = 0.0
    metrics: dict[str, float] = {}
    if isinstance(reward_entry, list) and reward_entry:
        score = _safe_float(reward_entry[0])
        if len(reward_entry) > 1 and isinstance(reward_entry[1], dict):
            metrics = {str(key): _safe_float(value) for key, value in reward_entry[1].items()}
    elif isinstance(reward_entry, dict):
        metrics = {str(key): _safe_float(value) for key, value in reward_entry.items()}
        score = metrics.get("overall_score", 0.0)

    normalized_metric = metric.strip().lower().replace("-", "_")
    if normalized_metric in {"overall", "overall_score", "raw_score"}:
        return float(metrics.get("overall_score", score)), metrics
    if normalized_metric == "goal":
        goal = metrics.get("goal", score)
        return float(goal / 10.0 if normalize else goal), metrics
    if normalized_metric == "relationship":
        relationship = metrics.get("relationship", score)
        return float((relationship + 5.0) / 10.0 if normalize else relationship), metrics
    if normalized_metric in {"goal_relationship", "goal_plus_relationship"}:
        goal = metrics.get("goal", 0.0)
        relationship = metrics.get("relationship", 0.0)
        if normalize:
            return float(0.5 * ((goal / 10.0) + ((relationship + 5.0) / 10.0))), metrics
        return float(goal + relationship), metrics
    raise ValueError(
        "Unsupported SOTOPIA-PI label_metric "
        f"'{metric}'. Expected overall_score, goal, relationship, or goal_relationship."
    )


def _select_target_agents(agent_names: list[str], agent_role: str) -> list[str]:
    normalized = agent_role.strip().lower().replace("-", "_")
    if normalized in {"both", "all"}:
        return list(agent_names[:2])
    if normalized in {"first", "agent1", "a"}:
        return [agent_names[0]]
    if normalized in {"second", "agent2", "b"}:
        return [agent_names[1]]
    if agent_role in agent_names:
        return [agent_role]
    raise ValueError(
        f"Unsupported agent_role '{agent_role}'. Use both, first, second, or an agent name."
    )


def _normalize_social_goals(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        merged: dict[str, Any] = {}
        for item in value:
            if isinstance(item, dict):
                merged.update(item)
        return merged
    return {}


def _infer_sotopia_action_type(text: str) -> MacroAction:
    normalized = text.strip().lower()
    if normalized.startswith('said: "') or normalized.startswith("said:"):
        return MacroAction.SPEAK
    if normalized.startswith('[speak]') or normalized.startswith("speak "):
        return MacroAction.SPEAK
    if normalized.startswith("[non-verbal communication]"):
        return MacroAction.NON_VERBAL
    if normalized.startswith("[action]"):
        return MacroAction.ACTION
    return MacroAction.ACTION


def _clean_action_payload(text: str) -> str:
    if text.startswith('said: "'):
        payload = text[len('said: "') :]
        if payload.endswith('"'):
            payload = payload[:-1]
        return payload.strip()
    if text.startswith("said:"):
        return text[len("said:") :].strip().strip('"')
    if text.lower().startswith("[speak]"):
        payload = text[len("[speak]") :].strip()
        if payload.lower().startswith("said:"):
            payload = payload[len("said:") :].strip().strip('"')
        return payload
    if text.lower().startswith("[non-verbal communication]"):
        return text[len("[non-verbal communication]") :].strip()
    if text.lower().startswith("[action]"):
        return text[len("[action]") :].strip()
    return text.strip()


def _format_action_text(action_type: MacroAction, payload_text: str) -> str:
    if action_type == MacroAction.FINISH:
        return "[finish]"
    if action_type == MacroAction.LEAVE:
        return "[leave]"
    if action_type == MacroAction.NONE:
        return "[none]"
    payload_text = payload_text.strip()
    if action_type == MacroAction.SPEAK:
        if not payload_text:
            return "[speak]"
        return f"[speak] {payload_text}"
    if action_type == MacroAction.NON_VERBAL:
        if not payload_text:
            return "[non-verbal communication]"
        return f"[non-verbal communication] {payload_text}"
    if not payload_text:
        return "[action]"
    return f"[action] {payload_text}"


def _render_history(history: list[SotopiaPiDialogueEvent]) -> str:
    if not history:
        return "<empty>"
    lines: list[str] = []
    for index, event in enumerate(history):
        if event.action_type in {MacroAction.FINISH, MacroAction.LEAVE}:
            lines.append(f"Turn {index} {event.speaker} left the conversation")
        elif event.action_type == MacroAction.NONE:
            lines.append(f"Turn {index} {event.speaker} did nothing")
        elif event.action_type == MacroAction.SPEAK:
            lines.append(f"Turn {index} {event.speaker} said: {event.payload_text}")
        elif event.action_type == MacroAction.NON_VERBAL:
            lines.append(f"Turn {index} {event.speaker} non-verbal: {event.payload_text}")
        else:
            lines.append(f"Turn {index} {event.speaker} action: {event.payload_text}")
    return "\n".join(lines)


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def _optional_str(value: Any) -> str | None:
    if value is None or value == "":
        return None
    return str(value)


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
