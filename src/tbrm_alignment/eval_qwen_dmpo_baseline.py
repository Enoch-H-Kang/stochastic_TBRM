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

from .action_schema import MacroAction, benchmark_valid_actions
from .dmpo_adapter import infer_dmpo_macro_action
from .eval_dmpo_benchmark import (
    _augment_webshop_state_text,
    _config_name,
    _count_react_actions,
    _display_benchmark,
    _extract_action_or_none,
    _looks_like_webshop_preamble,
    _is_webshop_env_action_available,
    _webshop_current_task_boundary,
    load_dmpo_task_setup,
    run_episode,
    summarize,
)
from .offline_data import write_trajectory_jsonl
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default="webshop", choices=("webshop", "scienceworld", "sciworld", "alfworld"))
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
    return parser.parse_args()


class DirectQwenDMPOAgent:
    def __init__(self, config: QwenBaselineConfig) -> None:
        self.config = config
        self.benchmark_name = _display_benchmark(config.benchmark_name)
        self.current_task_id: str | None = None
        self.last_decision: dict[str, Any] = {}

    def start_episode(self, *, task_id: str | None = None) -> None:
        self.current_task_id = task_id
        self.last_decision = {}

    def __call__(self, history: list[dict[str, str]]) -> str:
        raw_response = self._generate_text(history)
        response = self._cleanup_response(raw_response)
        action = _extract_action_or_none(response)
        action_available = None
        macro_action = MacroAction.CLICK
        if _config_name(self.benchmark_name) == "webshop" and action is not None:
            action_available = _is_webshop_env_action_available(action, history)
        if action is not None:
            try:
                macro_action = infer_dmpo_macro_action(self.benchmark_name, action)
            except ValueError:
                macro_action = MacroAction.CLICK
        self.last_decision = {
            "policy": "qwen_direct",
            "macro_action": macro_action.value,
            "response_action": action,
            "response_source": "qwen_direct",
            "action_available": action_available,
        }
        if action is None:
            self.last_decision["action_issue"] = "missing_action"
        elif action_available is False:
            self.last_decision["action_issue"] = "unavailable_action"
        return response

    def _generate_text(self, history: list[dict[str, str]]) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are controlling a ReAct-style benchmark agent. "
                    "Choose the next valid environment action directly from the current observation. "
                    "For WebShop, use search[keywords] when search is available, or click[value] "
                    "where value exactly matches one listed clickable. Do not output observations, "
                    "analysis blocks, or extra commentary."
                ),
            },
            *history,
            {
                "role": "user",
                "content": (
                    "Output exactly two lines:\n"
                    "Thought: <one concise reason>\n"
                    "Action: <one valid environment action>"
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
        return benchmark_valid_actions(self.benchmark_name)

    def _render_state(self, history: list[dict[str, str]]) -> str:
        critic_history = self._critic_history(history)
        valid_actions = ", ".join(action.value for action in benchmark_valid_actions(self.benchmark_name))
        sections = [
            ("Benchmark", self.benchmark_name),
            ("TaskId", self.current_task_id or "<unknown>"),
            ("TurnIndex", str(_count_react_actions(critic_history))),
            ("ValidActions", valid_actions),
            ("History", self._render_conversation(critic_history) or "<empty>"),
        ]
        state_text = "\n\n".join(f"[{title}]\n{content}" for title, content in sections)
        if _config_name(self.benchmark_name) == "webshop":
            return _augment_webshop_state_text(state_text)
        return state_text

    def _critic_history(self, history: list[dict[str, str]]) -> list[dict[str, str]]:
        if _config_name(self.benchmark_name) != "webshop":
            return history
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
        benchmark_name=_display_benchmark(args.benchmark),
        generator_model=args.generator_model,
        generator_api_base_url=args.generator_api_base_url,
        generator_api_key=args.generator_api_key,
        max_new_tokens=args.max_new_tokens,
        generation_temperature=args.generation_temperature,
        top_p=args.top_p,
        request_timeout=args.request_timeout,
    )
    agent = DirectQwenDMPOAgent(config)
    records: list[dict[str, Any]] = []
    online_trajectories = []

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
            episode_index = 0
            for task in tasks_iter:
                if episode_index >= args.episodes:
                    break
                if task_id_allowlist is not None and str(task.task_id) not in task_id_allowlist:
                    continue
                state, decisions, trajectory = run_episode(
                    task,
                    agent,
                    dict(env_config),
                    collect_trajectory=trajectory_path is not None,
                    episode_index=episode_index,
                )
                if trajectory is not None:
                    online_trajectories.append(trajectory)
                record = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "benchmark": _display_benchmark(args.benchmark),
                    "split": args.split,
                    "episode_index": episode_index,
                    "task_id": str(task.task_id),
                    "success": bool(state.success),
                    "reward": state.reward,
                    "steps": state.steps,
                    "terminate_reason": state.terminate_reason,
                    "decisions": decisions,
                }
                records.append(record)
                handle.write(json.dumps(record, sort_keys=True) + "\n")
                episode_index += 1
    finally:
        import os

        os.chdir(previous_cwd)

    if trajectory_path is not None:
        write_trajectory_jsonl(trajectory_path, online_trajectories)

    dump_json(
        output_dir / "summary.json",
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "dmpo_root": str(dmpo_root),
            "benchmark": _display_benchmark(args.benchmark),
            "split": args.split,
            "episodes_requested": args.episodes,
            "episodes_completed": len(records),
            "part_num": args.part_num,
            "part_idx": args.part_idx,
            "seed": args.seed,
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
