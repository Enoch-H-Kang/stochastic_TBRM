"""Run stochastic-TBRM macro selection with an OpenAI-compatible micro policy."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
from typing import Any, Sequence

import httpx
import torch

from .action_schema import MacroAction, UNIVERSAL_ACTION_ORDER
from .dmpo_adapter import infer_dmpo_macro_action
from .offline_data import load_trajectory_jsonl
from .runtime import build_model_from_config, load_yaml_config, set_global_seed
from .stochastic_tbrm import TurnTransition


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Training YAML config.")
    parser.add_argument("--checkpoint-dir", required=True, help="TBRM checkpoint.")
    parser.add_argument(
        "--prepared-file",
        help="Prepared trajectory JSONL. Defaults to dataset.prepared_file in config.",
    )
    parser.add_argument(
        "--benchmark",
        help="Benchmark name override. Defaults to dataset.benchmark_name in config.",
    )
    parser.add_argument("--output-file", required=True, help="JSONL output path.")
    parser.add_argument("--max-examples", type=int, default=5)
    parser.add_argument("--selection", choices=("head", "tail", "random"), default="head")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--macro-action-temperature", type=float, default=1.0)
    parser.add_argument(
        "--argmax-macro-action",
        action="store_true",
        help="Use argmax Q instead of sampling from softmax(Q).",
    )
    parser.add_argument(
        "--generator-model",
        default=os.environ.get("GENERATOR_MODEL", "Qwen/Qwen3.5-4B"),
        help="Model name served by the OpenAI-compatible endpoint.",
    )
    parser.add_argument(
        "--api-base-url",
        default=os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1"),
        help="OpenAI-compatible base URL, for example http://localhost:8000/v1.",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", "EMPTY"),
        help="Bearer token for the OpenAI-compatible endpoint.",
    )
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--generation-temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--request-timeout", type=float, default=120.0)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Select macro actions and write prompts without calling the generator.",
    )
    parser.add_argument(
        "--include-state",
        action="store_true",
        help="Include full state text in the JSONL records.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    seed = args.seed
    if seed is None:
        seed = int(config.get("evaluation", {}).get("seed", config.get("training", {}).get("seed", 42)))
    set_global_seed(seed)

    dataset_cfg = dict(config.get("dataset", {}))
    prepared_file = args.prepared_file or dataset_cfg.get("prepared_file")
    if not prepared_file:
        raise ValueError("Pass --prepared-file or set dataset.prepared_file in the config.")
    benchmark_name = args.benchmark or dataset_cfg.get("benchmark_name")
    if not benchmark_name:
        raise ValueError("Pass --benchmark or set dataset.benchmark_name in the config.")

    transitions = select_transitions(
        flatten_transitions(load_trajectory_jsonl(prepared_file)),
        max_examples=args.max_examples,
        selection=args.selection,
        seed=seed,
    )
    if not transitions:
        raise ValueError("No transitions selected.")

    model = build_model_from_config(config, checkpoint_dir=args.checkpoint_dir)
    model.eval()

    output_path = Path(args.output_file).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for index, transition in enumerate(transitions):
            decision = select_macro_action(
                model,
                transition,
                temperature=args.macro_action_temperature,
                sample=not args.argmax_macro_action,
            )
            messages = build_messages(
                benchmark_name=str(benchmark_name),
                transition=transition,
                macro_action=decision["macro_action"],
            )
            response = None
            cleaned_response = None
            if not args.dry_run:
                response = call_chat_completions(
                    api_base_url=args.api_base_url,
                    api_key=args.api_key,
                    generator_model=args.generator_model,
                    messages=messages,
                    max_tokens=args.max_tokens,
                    temperature=args.generation_temperature,
                    top_p=args.top_p,
                    timeout=args.request_timeout,
                )
                cleaned_response = cleanup_response(response)

            record = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "index": index,
                "benchmark": str(benchmark_name),
                "episode_id": transition.episode_id,
                "task_id": transition.task_id,
                "turn_index": transition.turn_index,
                "reference_macro_action": transition.action_type.value,
                "reference_action_text": transition.action_text,
                "selected_macro_action": decision["macro_action"].value,
                "macro_action_probs": decision["probs"],
                "macro_action_q_values": decision["q_values"],
                "generator_model": args.generator_model,
                "dry_run": args.dry_run,
                "messages": messages,
                "response": response,
                "cleaned_response": cleaned_response,
                "action_matches_selected_macro": action_matches_macro(
                    str(benchmark_name),
                    cleaned_response,
                    decision["macro_action"],
                )
                if cleaned_response
                else None,
            }
            if args.include_state:
                record["state_text"] = transition.state_text
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            print(
                f"[{index + 1}/{len(transitions)}] "
                f"{transition.episode_id}:{transition.turn_index} "
                f"macro={decision['macro_action'].value}"
            )


def flatten_transitions(trajectories) -> list[TurnTransition]:
    return [
        transition
        for trajectory in trajectories
        for transition in trajectory.transitions
    ]


def select_transitions(
    transitions: Sequence[TurnTransition],
    *,
    max_examples: int,
    selection: str,
    seed: int,
) -> list[TurnTransition]:
    if max_examples <= 0 or max_examples >= len(transitions):
        return list(transitions)
    if selection == "head":
        return list(transitions[:max_examples])
    if selection == "tail":
        return list(transitions[-max_examples:])
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(transitions)), max_examples))
    return [transitions[index] for index in indices]


def select_macro_action(
    model,
    transition: TurnTransition,
    *,
    temperature: float,
    sample: bool,
) -> dict[str, Any]:
    valid_ids = tuple(int(item) for item in transition.valid_action_ids)
    with torch.inference_mode():
        raw_q_values = model.q_values([transition.state_text])[0]
        logits = model.macro_action_logits(
            [transition.state_text],
            [valid_ids],
            temperature=temperature,
        )[0]
        probabilities = torch.softmax(logits.float(), dim=0)
        if sample:
            selected_id = int(torch.distributions.Categorical(logits=logits.float()).sample().item())
        else:
            selected_id = int(torch.argmax(logits).item())

    return {
        "macro_action": UNIVERSAL_ACTION_ORDER[selected_id],
        "q_values": {
            UNIVERSAL_ACTION_ORDER[action_id].value: float(raw_q_values[action_id].detach().cpu())
            for action_id in valid_ids
        },
        "probs": {
            UNIVERSAL_ACTION_ORDER[action_id].value: float(probabilities[action_id].detach().cpu())
            for action_id in valid_ids
        },
    }


def build_messages(
    *,
    benchmark_name: str,
    transition: TurnTransition,
    macro_action: MacroAction,
) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are the micro policy for a ReAct-style language agent. "
                "A stochastic TBRM critic has already selected the macro action. "
                "Follow the selected macro action exactly. Do not output <think> blocks, "
                "analysis, observations, or extra commentary."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Benchmark: {benchmark_name}\n"
                f"Selected macro action: {macro_action.value}\n"
                f"Action rule: {macro_action_rule(benchmark_name, macro_action)}\n\n"
                f"Current state:\n{transition.state_text}\n\n"
                "Output exactly two lines:\n"
                "Thought: <one concise reason>\n"
                "Action: <one concrete environment action satisfying the action rule>"
            ),
        },
    ]


def call_chat_completions(
    *,
    api_base_url: str,
    api_key: str,
    generator_model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    top_p: float,
    timeout: float,
) -> str:
    url = f"{api_base_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": generator_model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
    }
    response = httpx.post(url, headers=headers, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    content = data["choices"][0]["message"]["content"]
    if isinstance(content, list):
        return "\n".join(str(item.get("text", item)) for item in content)
    return str(content)


def cleanup_response(response: str) -> str:
    text = response.strip()
    while "<think>" in text and "</think>" in text:
        before, rest = text.split("<think>", 1)
        _, after = rest.split("</think>", 1)
        text = (before + after).strip()
    for stop in ("\nObservation:", "\nTask:", "\n---"):
        if stop in text:
            text = text.split(stop, 1)[0].strip()
    return text


def action_matches_macro(
    benchmark_name: str,
    response: str | None,
    macro_action: MacroAction,
) -> bool | None:
    if not response or "Action:" not in response:
        return None
    action_text = response.split("Action:", 1)[1].strip()
    action_text = next((line.strip() for line in action_text.splitlines() if line.strip()), "")
    if not action_text:
        return None
    try:
        return infer_dmpo_macro_action(benchmark_name, action_text) == macro_action
    except ValueError:
        return False


def macro_action_rule(benchmark_name: str, action: MacroAction) -> str:
    benchmark = normalized_benchmark(benchmark_name)
    if benchmark == "webshop":
        if action == MacroAction.SEARCH:
            return "Use search[keywords]."
        if action == MacroAction.CLICK:
            return "Use click[value], where value is an available page option."
        if action == MacroAction.BUY:
            return "Use click[buy now]."
    if benchmark in {"scienceworld", "sciworld"}:
        return {
            MacroAction.SELECT: "Use a numeric option such as 0.",
            MacroAction.TELEPORT: "Begin the action with 'teleport to'.",
            MacroAction.FOCUS: "Begin the action with 'focus on'.",
            MacroAction.PICK_UP: "Begin the action with 'pick up'.",
            MacroAction.LOOK: "Use 'look around'.",
            MacroAction.LOOK_AT: "Begin the action with 'look at'.",
            MacroAction.WAIT: "Use 'wait1' or 'wait'.",
        }.get(action, f"Begin the action with '{action.value.replace('_', ' ')}'.")
    if benchmark == "alfworld":
        return {
            MacroAction.GO_TO: "Begin the action with 'go to'.",
            MacroAction.LOOK: "Begin the action with 'look' or 'look at'.",
            MacroAction.THINK: "Begin the action with 'think' or 'brainstorm'.",
            MacroAction.TOGGLE: "Begin the action with 'toggle', 'turn on', or 'turn off'.",
        }.get(action, f"Begin the action with '{action.value.replace('_', ' ')}'.")
    return f"Use action type '{action.value}'."


def normalized_benchmark(name: str) -> str:
    normalized = name.strip().lower().replace("-", "_")
    aliases = {
        "web_shop": "webshop",
        "science_world": "scienceworld",
        "alf_world": "alfworld",
    }
    return aliases.get(normalized, normalized)


if __name__ == "__main__":
    main()
