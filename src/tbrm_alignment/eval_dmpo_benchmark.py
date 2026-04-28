"""Evaluate a stochastic-TBRM macro critic on DMPO benchmark environments."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Iterable

import torch

from .action_schema import MacroAction, UNIVERSAL_ACTION_ORDER, benchmark_valid_actions
from .dmpo_adapter import infer_dmpo_macro_action
from .runtime import (
    build_model_from_config,
    dump_json,
    load_yaml_config,
    parse_device_map,
    parse_torch_dtype,
    set_global_seed,
)


@dataclass(frozen=True)
class DMPOEvalConfig:
    benchmark_name: str
    macro_action_temperature: float = 1.0
    sample_macro_action: bool = True
    max_new_tokens: int = 192
    generation_temperature: float = 0.0
    top_p: float = 1.0
    do_sample: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Training YAML config.")
    parser.add_argument("--checkpoint-dir", required=True, help="Stochastic-TBRM checkpoint.")
    parser.add_argument(
        "--benchmark",
        choices=("webshop", "scienceworld", "sciworld", "alfworld"),
        help="Override dataset.benchmark_name from the config.",
    )
    parser.add_argument("--split", default="test", choices=("train", "dev", "test"))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-dir")
    parser.add_argument(
        "--dmpo-root",
        default="/home/ehwkang/TBRM/benchmark_deps/DMPO",
        help="Path to the cloned swt-user/DMPO repository.",
    )
    parser.add_argument(
        "--generator-model",
        default="Qwen/Qwen3-4B-Instruct-2507",
        help="Causal LM used for the ReAct thought/action payload.",
    )
    parser.add_argument("--generator-torch-dtype", default="bfloat16")
    parser.add_argument("--generator-device-map", default="auto")
    parser.add_argument("--macro-action-temperature", type=float, default=1.0)
    parser.add_argument(
        "--argmax-macro-action",
        action="store_true",
        help="Use argmax Q instead of sampling from softmax(Q).",
    )
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--generation-temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--override", action="store_true")
    return parser.parse_args()


class StochasticTBRMDMPOAgent:
    def __init__(
        self,
        model,
        *,
        benchmark_name: str,
        generator_model_name: str,
        generator_torch_dtype: torch.dtype | None,
        generator_device_map: str | dict[str, Any] | None,
        config: DMPOEvalConfig,
    ) -> None:
        self.model = model
        self.benchmark_name = _display_benchmark(benchmark_name)
        self.config = config
        self.generator_model, self.generator_tokenizer = self._load_generator(
            generator_model_name,
            torch_dtype=generator_torch_dtype,
            device_map=generator_device_map,
        )

    def __call__(self, history: list[dict[str, str]]) -> str:
        state_text = self._render_state(history)
        macro_action, q_values = self._select_macro_action(state_text)
        response = self._generate_response(history, macro_action)
        response = self._cleanup_response(response)
        response = self._ensure_action(response, macro_action)
        self.last_decision = {
            "macro_action": macro_action.value,
            "q_values": q_values,
        }
        return response

    def _select_macro_action(self, state_text: str) -> tuple[MacroAction, dict[str, float]]:
        valid_actions = benchmark_valid_actions(self.benchmark_name)
        valid_ids = [UNIVERSAL_ACTION_ORDER.index(action) for action in valid_actions]
        with torch.inference_mode():
            logits = self.model.macro_action_logits(
                [state_text],
                [valid_ids],
                temperature=self.config.macro_action_temperature,
            )[0]
            if self.config.sample_macro_action:
                selected_id = int(torch.distributions.Categorical(logits=logits).sample().item())
            else:
                selected_id = int(torch.argmax(logits).item())
        q_values = {
            UNIVERSAL_ACTION_ORDER[index].value: float(logits[index].detach().cpu())
            for index in valid_ids
        }
        return UNIVERSAL_ACTION_ORDER[selected_id], q_values

    def _generate_response(
        self,
        history: list[dict[str, str]],
        macro_action: MacroAction,
    ) -> str:
        messages = [
            {
                "role": "system",
                "content": self._system_prompt(macro_action),
            },
            {
                "role": "user",
                "content": (
                    f"Benchmark: {self.benchmark_name}\n"
                    f"Selected macro action: {macro_action.value}\n\n"
                    f"{self._render_conversation(history)}\n\n"
                    "Output exactly:\n"
                    "Thought: <one concise reason>\n"
                    "Action: <one environment action>"
                ),
            },
        ]
        prompt = self._render_generation_prompt(messages)
        encoded = self.generator_tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.model.max_state_length,
        )
        encoded = {
            key: value.to(self.generator_model.device)
            for key, value in encoded.items()
        }
        prompt_length = encoded["input_ids"].shape[1]
        generation_kwargs = dict(
            **encoded,
            max_new_tokens=self.config.max_new_tokens,
            do_sample=self.config.do_sample,
            pad_token_id=self.generator_tokenizer.pad_token_id,
            eos_token_id=self.generator_tokenizer.eos_token_id,
        )
        if self.config.do_sample:
            generation_kwargs["temperature"] = self.config.generation_temperature
            generation_kwargs["top_p"] = self.config.top_p
        output = self.generator_model.generate(**generation_kwargs)
        new_tokens = output[0][prompt_length:]
        return self.generator_tokenizer.decode(new_tokens, skip_special_tokens=True)

    def _system_prompt(self, macro_action: MacroAction) -> str:
        command_rule = _command_rule(self.benchmark_name, macro_action)
        return (
            "You are controlling a ReAct-style language agent. "
            "A macro action has already been selected by a critic. "
            f"The Action line must satisfy this rule: {command_rule}. "
            "Do not mention the macro action. Do not output observations."
        )

    def _render_state(self, history: list[dict[str, str]]) -> str:
        valid_actions = ", ".join(
            action.value for action in benchmark_valid_actions(self.benchmark_name)
        )
        sections = [
            ("Benchmark", self.benchmark_name),
            ("TurnIndex", str(sum(1 for item in history if item["role"] == "assistant"))),
            ("ValidActions", valid_actions),
            ("History", self._render_conversation(history)),
        ]
        return "\n\n".join(f"[{title}]\n{content}" for title, content in sections)

    @staticmethod
    def _render_conversation(history: list[dict[str, str]]) -> str:
        return "\n\n".join(
            f"{item['role'].upper()}:\n{item['content']}" for item in history
        )

    def _render_generation_prompt(self, messages: list[dict[str, str]]) -> str:
        if hasattr(self.generator_tokenizer, "apply_chat_template"):
            return self.generator_tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return "\n\n".join(f"{item['role'].upper()}:\n{item['content']}" for item in messages)

    @staticmethod
    def _cleanup_response(response: str) -> str:
        response = response.strip()
        for stop in ("\nObservation:", "\nTask:", "\n---"):
            if stop in response:
                response = response.split(stop, 1)[0].strip()
        return response

    def _ensure_action(self, response: str, macro_action: MacroAction) -> str:
        if "Action:" not in response:
            return _fallback_response(self.benchmark_name, macro_action)
        try:
            inferred = infer_dmpo_macro_action(self.benchmark_name, _extract_action(response))
        except ValueError:
            return _fallback_response(self.benchmark_name, macro_action)
        if inferred != macro_action:
            return _fallback_response(self.benchmark_name, macro_action)
        return response

    @staticmethod
    def _load_generator(
        model_name: str,
        *,
        torch_dtype: torch.dtype | None,
        device_map: str | dict[str, Any] | None,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        kwargs: dict[str, Any] = {"trust_remote_code": True}
        if torch_dtype is not None:
            kwargs["dtype"] = torch_dtype
        if device_map is not None:
            kwargs["device_map"] = device_map
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        model.eval()
        return model, tokenizer


def run_episode(task, agent, env_config: dict[str, Any]):
    import eval_agent.envs as envs

    env = getattr(envs, env_config["env_class"])(task, **env_config)
    _, state = env.reset()
    decisions: list[dict[str, Any]] = []
    while not state.finished:
        try:
            llm_output = agent(state.history)
            decisions.append(dict(getattr(agent, "last_decision", {})))
        except Exception as exc:  # noqa: BLE001
            state.success = False
            state.finished = True
            state.terminate_reason = f"agent_error: {exc}"
            break
        _, state = env.step(llm_output)
    return state, decisions


def load_dmpo_task_setup(dmpo_root: Path, benchmark_name: str, split: str):
    import eval_agent.tasks as tasks

    config_name = _config_name(benchmark_name)
    with (dmpo_root / "eval_agent" / "configs" / "task" / f"{config_name}.json").open(
        "r",
        encoding="utf-8",
    ) as handle:
        exp_config = json.load(handle)

    env_config = exp_config["env_config"]
    if env_config["env_class"] == "WebShopEnv":
        from webshop.web_agent_site.envs import WebAgentTextEnv

        env_config["env"] = WebAgentTextEnv(observation_mode="text", human_goals=True)
    elif env_config["env_class"] == "SciWorldEnv":
        from scienceworld import ScienceWorldEnv
        from eval_agent.utils.replace_sciworld_score import sciworld_monkey_patch

        sciworld_monkey_patch()
        env_config["env"] = ScienceWorldEnv(
            "",
            serverPath=str(dmpo_root / env_config["env_jar_path"]),
            envStepLimit=200,
        )

    task_class = getattr(tasks, exp_config["task"]["task_class"])
    all_tasks, total_tasks = task_class.load_tasks(split, part_num=1, part_idx=-1)
    return all_tasks, total_tasks, env_config


def summarize(records: list[dict[str, Any]]) -> dict[str, float | int]:
    if not records:
        return {
            "episodes": 0,
            "avg_reward": 0.0,
            "success_rate": 0.0,
            "avg_steps": 0.0,
        }
    rewards = [record["reward"] for record in records if record["reward"] is not None]
    return {
        "episodes": len(records),
        "avg_reward": sum(rewards) / len(records) if rewards else 0.0,
        "success_rate": sum(1 for record in records if record["success"]) / len(records),
        "avg_steps": sum(record["steps"] for record in records) / len(records),
    }


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    benchmark_name = args.benchmark or config.get("dataset", {}).get("benchmark_name")
    if not benchmark_name:
        raise ValueError("Provide --benchmark or dataset.benchmark_name in the config.")

    seed = args.seed
    if seed is None:
        seed = int(config.get("evaluation", {}).get("seed", config.get("training", {}).get("seed", 42)))
    set_global_seed(seed)

    dmpo_root = Path(args.dmpo_root).expanduser().resolve()
    sys.path.insert(0, str(dmpo_root))

    previous_cwd = Path.cwd()
    output_dir = (
        Path(args.output_dir).expanduser()
        if args.output_dir
        else Path(args.checkpoint_dir).expanduser() / f"dmpo_{_config_name(benchmark_name)}_{args.split}_eval"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    model = build_model_from_config(config, checkpoint_dir=args.checkpoint_dir)
    model.eval()
    agent = StochasticTBRMDMPOAgent(
        model,
        benchmark_name=benchmark_name,
        generator_model_name=args.generator_model,
        generator_torch_dtype=parse_torch_dtype(args.generator_torch_dtype),
        generator_device_map=parse_device_map(args.generator_device_map),
        config=DMPOEvalConfig(
            benchmark_name=_display_benchmark(benchmark_name),
            macro_action_temperature=args.macro_action_temperature,
            sample_macro_action=not args.argmax_macro_action,
            max_new_tokens=args.max_new_tokens,
            generation_temperature=args.generation_temperature,
            top_p=args.top_p,
            do_sample=args.do_sample,
        ),
    )

    records: list[dict[str, Any]] = []
    records_path = output_dir / "episodes.jsonl"
    try:
        import os

        os.chdir(dmpo_root)
        tasks_iter, total_tasks, env_config = load_dmpo_task_setup(
            dmpo_root,
            benchmark_name,
            args.split,
        )
        with records_path.open("w", encoding="utf-8") as handle:
            for episode_index, task in enumerate(tasks_iter):
                if episode_index >= args.episodes:
                    break
                state, decisions = run_episode(task, agent, dict(env_config))
                record = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "benchmark": _display_benchmark(benchmark_name),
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
    finally:
        import os

        os.chdir(previous_cwd)

    dump_json(
        output_dir / "summary.json",
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "config": str(Path(args.config).resolve()),
            "checkpoint_dir": str(Path(args.checkpoint_dir).resolve()),
            "dmpo_root": str(dmpo_root),
            "benchmark": _display_benchmark(benchmark_name),
            "split": args.split,
            "episodes_requested": args.episodes,
            "episodes_completed": len(records),
            "seed": seed,
            "policy": asdict(agent.config),
            "summary": summarize(records),
        },
    )


def _extract_action(response: str) -> str:
    marker = response.split("Action:", 1)[1].strip()
    return next((line.strip() for line in marker.splitlines() if line.strip()), "")


def _command_rule(benchmark_name: str, action: MacroAction) -> str:
    benchmark = _config_name(benchmark_name)
    if benchmark == "webshop":
        if action == MacroAction.SEARCH:
            return "use search[keywords]"
        if action == MacroAction.CLICK:
            return "use click[value], where value is an available page option"
        if action == MacroAction.BUY:
            return "use click[buy now]"
    if benchmark == "scienceworld":
        return {
            MacroAction.SELECT: "use a numeric option such as 0",
            MacroAction.TELEPORT: "begin with teleport to",
            MacroAction.FOCUS: "begin with focus on",
            MacroAction.PICK_UP: "begin with pick up",
            MacroAction.LOOK: "use look around",
            MacroAction.LOOK_AT: "begin with look at",
        }.get(action, f"begin with {action.value.replace('_', ' ')}")
    if benchmark == "alfworld":
        return {
            MacroAction.GO_TO: "begin with go to",
            MacroAction.LOOK: "begin with look or look at",
            MacroAction.THINK: "begin with think or brainstorm",
            MacroAction.TOGGLE: "begin with toggle, turn on, or turn off",
        }.get(action, f"begin with {action.value.replace('_', ' ')}")
    return f"use action type {action.value}"


def _fallback_response(benchmark_name: str, action: MacroAction) -> str:
    benchmark = _config_name(benchmark_name)
    command = "look around"
    if benchmark == "webshop":
        command = {
            MacroAction.SEARCH: "search[product]",
            MacroAction.CLICK: "click[back to search]",
            MacroAction.BUY: "click[buy now]",
        }.get(action, "click[back to search]")
    elif benchmark == "scienceworld":
        command = {
            MacroAction.SELECT: "0",
            MacroAction.TELEPORT: "teleport to kitchen",
            MacroAction.FOCUS: "focus on object",
            MacroAction.PICK_UP: "pick up object",
            MacroAction.LOOK_AT: "look at object",
            MacroAction.WAIT: "wait1",
        }.get(action, f"{action.value.replace('_', ' ')} object")
        if action == MacroAction.LOOK:
            command = "look around"
    elif benchmark == "alfworld":
        command = {
            MacroAction.GO_TO: "go to countertop 1",
            MacroAction.TAKE: "take object 1 from countertop 1",
            MacroAction.PUT: "put object 1 in/on countertop 1",
            MacroAction.LOOK: "look",
            MacroAction.THINK: "think of a new approach",
            MacroAction.TOGGLE: "toggle object 1",
        }.get(action, f"{action.value.replace('_', ' ')} object 1")
    return f"Thought: I will take the selected type of action.\nAction: {command}"


def _config_name(name: str) -> str:
    normalized = name.strip().lower().replace("-", "_")
    if normalized in {"science_world", "scienceworld", "sciworld"}:
        return "scienceworld"
    if normalized in {"alf_world", "alfworld"}:
        return "alfworld"
    return "webshop" if normalized in {"web_shop", "webshop"} else normalized


def _display_benchmark(name: str) -> str:
    config_name = _config_name(name)
    if config_name == "webshop":
        return "WebShop"
    if config_name == "scienceworld":
        return "ScienceWorld"
    if config_name == "alfworld":
        return "ALFWorld"
    return name


if __name__ == "__main__":
    main()
