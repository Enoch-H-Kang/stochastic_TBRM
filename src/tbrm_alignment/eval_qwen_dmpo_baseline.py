"""Evaluate a direct Qwen policy on DMPO benchmark environments.

This is a no-TBRM baseline: Qwen sees the ReAct history and chooses the
environment action directly. It intentionally does not use the TBRM macro
controller or the WebShop structured macro executor.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import httpx

from .action_schema import MacroAction, benchmark_action_schema, benchmark_valid_actions
from .dmpo_adapter import infer_dmpo_macro_action
from .eval_dmpo_benchmark import (
    _augment_webshop_state_text,
    _config_name,
    _count_react_actions,
    _display_benchmark,
    _extract_action_or_none,
    _looks_like_webshop_preamble,
    _is_webshop_env_action_available,
    _rank_environment_commands,
    _webshop_current_task_boundary,
    load_dmpo_task_setup,
    run_episode,
    summarize,
)
from .dmpo_state_features import (
    augment_dmpo_state_text,
    canonical_dmpo_history,
    structured_dmpo_command_candidates,
)
from .environment_actions import commands_by_macro_action, executable_commands_for_policy
from .offline_data import append_trajectory_jsonl
from .paired_eval import generator_endpoint_identity
from .runtime import dump_json, set_global_seed


@dataclass(frozen=True)
class QwenBaselineConfig:
    benchmark_name: str
    generator_model: str = "Qwen/Qwen3.5-4B"
    generator_api_base_url: str = "http://127.0.0.1:8000/v1"
    generator_api_key: str = "EMPTY"
    max_new_tokens: int = 192
    generation_temperature: float = 0.0
    top_p: float = 1.0
    request_timeout: float = 120.0
    critic_history_window_messages: int | None = None
    generator_history_window_messages: int | None = None
    environment_valid_action_constraint: bool = False
    environment_command_limit: int = 128
    structured_observation_action_constraint: bool = False
    structured_command_limit_per_macro: int = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default="webshop", choices=("webshop", "scienceworld", "sciworld", "alfworld"))
    parser.add_argument(
        "--trajectory-benchmark",
        choices=(
            "webshop", "scienceworld", "scienceworld_refined", "scienceworld_phase",
            "alfworld", "alfworld_refined", "alfworld_phase",
        ),
        help=(
            "Optional macro abstraction used only for recorded offline trajectories; "
            "the environment benchmark remains --benchmark."
        ),
    )
    parser.add_argument("--split", default="test", choices=("train", "dev", "test"))
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dmpo-root", default="benchmark_deps/DMPO")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--generator-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--generator-api-base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--generator-api-key", default="EMPTY")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--generation-temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--request-timeout", type=float, default=120.0)
    parser.add_argument("--critic-history-window-messages", type=int)
    parser.add_argument(
        "--generator-history-window-messages",
        type=int,
        help="Optional goal-preserving recent-message window for direct generation.",
    )
    parser.add_argument(
        "--environment-valid-action-constraint",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Give the direct policy the same public executable-command inventory used by TBRM.",
    )
    parser.add_argument("--environment-command-limit", type=int, default=128)
    parser.add_argument(
        "--structured-observation-action-constraint",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Constrain direct actions to commands derived from the visible text history; "
            "intended for the same ALFWorld interface used by the macro executor."
        ),
    )
    parser.add_argument("--structured-command-limit-per-macro", type=int, default=8)
    parser.add_argument(
        "--offline-trajectory-file",
        help="Optional JSONL path for saving online rollouts in stochastic-TBRM trajectory format.",
    )
    parser.add_argument(
        "--task-id-file",
        help="Optional newline-delimited task-id allowlist. Useful for collecting train rollouts on SFT tasks.",
    )
    parser.add_argument("--part-num", type=int, default=1)
    parser.add_argument("--part-idx", type=int, default=-1)
    parser.add_argument(
        "--episode-start",
        type=int,
        default=0,
        help="Zero-based offset within eligible tasks for deterministic evaluation sharding.",
    )
    parser.add_argument(
        "--require-base-generator",
        action="store_true",
        help="Reject an endpoint that publishes an attached adapter.",
    )
    return parser.parse_args()


class DirectQwenDMPOAgent:
    def __init__(self, config: QwenBaselineConfig) -> None:
        self.config = config
        self.benchmark_name = _display_benchmark(config.benchmark_name)
        self.current_task_id: str | None = None
        self.last_decision: dict[str, Any] = {}
        self.environment_valid_commands: tuple[str, ...] | None = None

    def start_episode(self, *, task_id: str | None = None) -> None:
        self.current_task_id = task_id
        self.last_decision = {}
        self.environment_valid_commands = None

    def set_environment_valid_commands(self, commands) -> None:
        self.environment_valid_commands = (
            None
            if commands is None
            else executable_commands_for_policy(commands)
        )

    def __call__(self, history: list[dict[str, str]]) -> str:
        valid_commands = self._policy_valid_commands(history)
        raw_response = self._generate_text(history)
        response = self._cleanup_response(raw_response)
        action = _extract_action_or_none(response)
        public_action_issue = None
        if (
            valid_commands is not None
            and action not in valid_commands
            and valid_commands
        ):
            public_action_issue = "not_in_public_action_inventory"
            fallback = next(
                (
                    command
                    for command in valid_commands
                    if command.lower() == "look around"
                ),
                valid_commands[0],
            )
            response = f"Thought: I will execute a valid available command.\nAction: {fallback}"
            action = fallback
        action_available = None
        macro_action = benchmark_valid_actions(self.benchmark_name)[0]
        if _config_name(self.benchmark_name) == "webshop" and action is not None:
            action_available = _is_webshop_env_action_available(action, history)
        if action is not None:
            try:
                macro_action = infer_dmpo_macro_action(
                    self.benchmark_name,
                    action,
                    history=history,
                )
            except ValueError:
                macro_action = benchmark_valid_actions(self.benchmark_name)[0]
        self.last_decision = {
            "policy": "qwen_direct",
            "macro_action": macro_action.value,
            "response_action": action,
            "response_source": "qwen_direct",
            "action_available": action_available,
            "environment_valid_command_count": len(valid_commands or ()),
        }
        if action is None:
            self.last_decision["action_issue"] = "missing_action"
        elif action_available is False:
            self.last_decision["action_issue"] = "unavailable_action"
        elif public_action_issue is not None:
            self.last_decision["action_issue"] = public_action_issue
        return response

    def _generate_text(self, history: list[dict[str, str]]) -> str:
        valid_command_prompt = ""
        valid_commands = self._policy_valid_commands(history)
        if valid_commands:
            shortlisted_commands = _rank_environment_commands(
                history,
                valid_commands,
                limit=max(1, self.config.environment_command_limit),
            )
            valid_command_prompt = (
                "\nChoose Action exactly from this public current-state command list:\n"
                + "\n".join(
                    f"{index}. {command}"
                    for index, command in enumerate(shortlisted_commands, start=1)
                )
            )
        generator_history = (
            canonical_dmpo_history(
                history,
                recent_messages=self.config.generator_history_window_messages,
            )
            if self.config.generator_history_window_messages is not None
            else history
        )
        memory_prompt = ""
        if self.config.generator_history_window_messages is not None:
            memory_state = augment_dmpo_state_text(
                self.benchmark_name,
                f"[Benchmark]\n{self.benchmark_name}\n\n[History]\n",
                features=("memory",),
                history=canonical_dmpo_history(history),
            )
            memory_prompt = "\nCurrent derived memory:\n" + memory_state.split(
                "\n\n[History]\n", 1
            )[0].strip()
        benchmark_kind = _config_name(self.benchmark_name)
        if benchmark_kind == "alfworld":
            action_interface = (
                "ALFWorld actions use plain text, never WebShop brackets: "
                "go to <receptacle>; take <object> from <receptacle>; "
                "put <object> in/on <receptacle>; open/close <receptacle>; "
                "use <lamp>; clean <object> with <sinkbasin>; "
                "heat <object> with <microwave>; cool <object> with <fridge>; "
                "look; inventory; or examine <entity>. Do not use search[...] or click[...]."
            )
        elif benchmark_kind == "webshop":
            action_interface = (
                "For WebShop, use search[keywords] when search is available, or "
                "click[value] where value exactly matches one listed clickable."
            )
        else:
            action_interface = (
                "Use one exact current-state ScienceWorld command from the supplied public list."
            )
        messages = [
            {
                "role": "system",
                "content": (
                    "You are controlling a ReAct-style benchmark agent. "
                    "Choose the next valid environment action directly from the current observation. "
                    f"{action_interface} Do not output observations, "
                    "analysis blocks, or extra commentary."
                ),
            },
            *generator_history,
            {
                "role": "user",
                "content": (
                    "Output exactly two lines:\n"
                    "Thought: <one concise reason>\n"
                    "Action: <one valid environment action>"
                    f"{memory_prompt}"
                    f"{valid_command_prompt}"
                ),
            },
        ]
        url = f"{self.config.generator_api_base_url.rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.config.generator_api_key:
            headers["Authorization"] = f"Bearer {self.config.generator_api_key}"
        payload = {
            "model": self.config.generator_model,
            "messages": messages,
            "max_tokens": self.config.max_new_tokens,
            "temperature": self.config.generation_temperature,
            "top_p": self.config.top_p,
        }
        response = httpx.post(
            url,
            headers=headers,
            json=payload,
            timeout=self.config.request_timeout,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        if isinstance(content, list):
            return "\n".join(str(item.get("text", item)) for item in content)
        return str(content)

    def _policy_valid_commands(
        self,
        history: list[dict[str, str]],
    ) -> tuple[str, ...] | None:
        if (
            self.config.environment_valid_action_constraint
            and self.environment_valid_commands is not None
        ):
            return self.environment_valid_commands
        if not self.config.structured_observation_action_constraint:
            return None
        commands: list[str] = []
        seen: set[str] = set()
        for macro_action in benchmark_valid_actions(self.benchmark_name):
            for command in structured_dmpo_command_candidates(
                self.benchmark_name,
                macro_action,
                history,
                limit=max(1, self.config.structured_command_limit_per_macro),
            ):
                if command not in seen:
                    seen.add(command)
                    commands.append(command)
        return tuple(commands)

    @staticmethod
    def _cleanup_response(response: str) -> str:
        response = response.strip()
        while "<think>" in response and "</think>" in response:
            before, rest = response.split("<think>", 1)
            _, after = rest.split("</think>", 1)
            response = (before + after).strip()
        for stop in ("\nObservation:", "\nTask:", "\n---"):
            if stop in response:
                response = response.split(stop, 1)[0].strip()
        return response.strip()

    def _state_valid_macro_actions(self, history: list[dict[str, str]]) -> tuple[MacroAction, ...]:
        valid_commands = self._policy_valid_commands(history)
        if valid_commands is not None:
            grouped = commands_by_macro_action(
                self.benchmark_name,
                valid_commands,
                history=history,
            )
            if grouped:
                return tuple(
                    action
                    for action in benchmark_valid_actions(self.benchmark_name)
                    if grouped.get(action)
                )
        return benchmark_valid_actions(self.benchmark_name)

    def _render_state(self, history: list[dict[str, str]]) -> str:
        critic_history = self._critic_history(history)
        memory_history = canonical_dmpo_history(history)
        valid_actions = ", ".join(action.value for action in benchmark_valid_actions(self.benchmark_name))
        sections = [
            ("Benchmark", self.benchmark_name),
            ("TaskId", self.current_task_id or "<unknown>"),
            ("TurnIndex", str(_count_react_actions(memory_history))),
            ("ValidActions", valid_actions),
            ("History", self._render_conversation(critic_history) or "<empty>"),
        ]
        state_text = "\n\n".join(f"[{title}]\n{content}" for title, content in sections)
        config_name = _config_name(self.benchmark_name)
        if config_name == "webshop":
            return _augment_webshop_state_text(state_text)
        if config_name in {"scienceworld", "sciworld", "alfworld"}:
            return augment_dmpo_state_text(
                self.benchmark_name,
                state_text,
                features=("memory",),
                history=memory_history,
            )
        return state_text

    def _critic_history(self, history: list[dict[str, str]]) -> list[dict[str, str]]:
        if _config_name(self.benchmark_name) != "webshop":
            return canonical_dmpo_history(
                history,
                recent_messages=self.config.critic_history_window_messages,
            )
        boundary = _webshop_current_task_boundary(history)
        if boundary is None:
            return history
        prefix = history[:2] if _looks_like_webshop_preamble(history[:2]) else []
        return [*prefix, *history[boundary:]]

    @staticmethod
    def _render_conversation(history: list[dict[str, str]]) -> str:
        return "\n\n".join(f"{item['role'].upper()}:\n{item['content']}" for item in history)


def _load_task_id_allowlist(path: str | None) -> set[str] | None:
    if path is None:
        return None
    task_ids: set[str] = set()
    with Path(path).expanduser().open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                if line.startswith("{"):
                    record = json.loads(line)
                    task_id = record.get("task_id")
                    if task_id is None:
                        raise ValueError(f"JSONL allowlist record lacks task_id: {path}")
                    task_ids.add(str(task_id))
                else:
                    task_ids.add(line)
    return task_ids


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    dmpo_root = Path(args.dmpo_root).expanduser().resolve()
    sys.path.insert(0, str(dmpo_root))

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "episodes.jsonl"
    trajectory_path = Path(args.offline_trajectory_file).expanduser().resolve() if args.offline_trajectory_file else None
    task_id_allowlist = _load_task_id_allowlist(args.task_id_file)

    config = QwenBaselineConfig(
        benchmark_name=_display_benchmark(args.trajectory_benchmark or args.benchmark),
        generator_model=args.generator_model,
        generator_api_base_url=args.generator_api_base_url,
        generator_api_key=args.generator_api_key,
        max_new_tokens=args.max_new_tokens,
        generation_temperature=args.generation_temperature,
        top_p=args.top_p,
        request_timeout=args.request_timeout,
        critic_history_window_messages=args.critic_history_window_messages,
        generator_history_window_messages=args.generator_history_window_messages,
        environment_valid_action_constraint=args.environment_valid_action_constraint,
        environment_command_limit=args.environment_command_limit,
        structured_observation_action_constraint=args.structured_observation_action_constraint,
        structured_command_limit_per_macro=args.structured_command_limit_per_macro,
    )
    action_interface = (
        "scienceworld_public_environment_commands"
        if config.environment_valid_action_constraint
        else (
            "alfworld_observation_derived_candidates"
            if config.structured_observation_action_constraint
            else "generator_free_text"
        )
    )
    agent = DirectQwenDMPOAgent(config)
    endpoint_identity = generator_endpoint_identity(
        args.generator_api_base_url,
        api_key=args.generator_api_key,
        timeout=min(args.request_timeout, 10.0),
    )
    if endpoint_identity.get("id") != args.generator_model:
        raise ValueError(
            f"Generator endpoint serves {endpoint_identity.get('id')!r}, "
            f"but --generator-model is {args.generator_model!r}."
        )
    if args.require_base_generator and endpoint_identity.get("adapter_sha256"):
        raise ValueError("This rollout requires the unmodified base generator endpoint.")
    records: list[dict[str, Any]] = []
    if trajectory_path is not None:
        trajectory_path.parent.mkdir(parents=True, exist_ok=True)
        trajectory_path.open("w", encoding="utf-8").close()

    previous_cwd = Path.cwd()
    try:
        import os

        os.chdir(dmpo_root)
        tasks_iter, _, env_config = load_dmpo_task_setup(
            dmpo_root,
            args.benchmark,
            args.split,
            part_num=args.part_num,
            part_idx=args.part_idx,
        )
        with records_path.open("w", encoding="utf-8") as handle:
            eligible_index = 0
            for task in tasks_iter:
                if task_id_allowlist is not None and str(task.task_id) not in task_id_allowlist:
                    continue
                if eligible_index < args.episode_start:
                    eligible_index += 1
                    continue
                if len(records) >= args.episodes:
                    break
                episode_index = eligible_index
                state, decisions, trajectory = run_episode(
                    task,
                    agent,
                    dict(env_config),
                    collect_trajectory=trajectory_path is not None,
                    episode_index=episode_index,
                    source_split=args.split,
                )
                if trajectory is not None:
                    assert trajectory_path is not None
                    append_trajectory_jsonl(trajectory_path, trajectory)
                record = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "benchmark": _display_benchmark(args.benchmark),
                    "split": args.split,
                    "episode_index": episode_index,
                    "task_id": str(task.task_id),
                    "task_game_file": (
                        str(task.game_file)
                        if getattr(task, "game_file", None) is not None
                        else None
                    ),
                    "success": bool(state.success),
                    "reward": state.reward,
                    "steps": state.steps,
                    "terminate_reason": state.terminate_reason,
                    "decisions": decisions,
                }
                records.append(record)
                handle.write(json.dumps(record, sort_keys=True) + "\n")
                handle.flush()
                eligible_index += 1
    finally:
        import os

        os.chdir(previous_cwd)

    dump_json(
        output_dir / "summary.json",
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "dmpo_root": str(dmpo_root),
            "benchmark": _display_benchmark(args.benchmark),
            "trajectory_benchmark": config.benchmark_name,
            "split": args.split,
            "episodes_requested": args.episodes,
            "episodes_completed": len(records),
            "part_num": args.part_num,
            "part_idx": args.part_idx,
            "episode_start": args.episode_start,
            "seed": args.seed,
            "generator_endpoint": endpoint_identity,
            "evaluation_contract": {
                "environment_benchmark": _display_benchmark(args.benchmark),
                "action_schema": benchmark_action_schema(config.benchmark_name).name,
                "split": args.split,
                "episode_start": args.episode_start,
                "episodes_requested": args.episodes,
                "episodes_completed": len(records),
                "seed": args.seed,
                "generator_model": args.generator_model,
                "max_new_tokens": args.max_new_tokens,
                "generation_temperature": args.generation_temperature,
                "top_p": args.top_p,
                "do_sample": False,
                "environment_valid_action_constraint": args.environment_valid_action_constraint,
                "environment_command_limit": (
                    args.environment_command_limit
                    if args.environment_valid_action_constraint
                    else args.structured_command_limit_per_macro
                ),
                "action_interface": action_interface,
            },
            "offline_trajectory_file": str(trajectory_path) if trajectory_path is not None else None,
            "policy": asdict(config),
            "summary": summarize(records),
        },
    )
    sys.stdout.flush()
    sys.stderr.flush()
    # The WebShop server can leave non-daemon helper threads alive after the
    # summary is written. This evaluator has no teardown API to call.
    import os

    os._exit(0)


if __name__ == "__main__":
    main()
