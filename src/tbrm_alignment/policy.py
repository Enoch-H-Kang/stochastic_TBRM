"""Macro-action policy for stochastic-TBRM rollouts."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Sequence

import torch

from .action_schema import ActionSchema, MacroAction, ParsedAction, UNIVERSAL_ACTION_ORDER
from .stochastic_tbrm import StochasticTBRMModel
from .usergym_adapter import RolloutPolicy, UserGymEpisodeRecord


@dataclass(frozen=True)
class MacroActionPolicyConfig:
    max_new_tokens: int = 96
    macro_action_temperature: float = 1.0
    generation_temperature: float = 0.8
    top_p: float = 0.95
    do_sample: bool = True
    repetition_penalty: float = 1.05


class StochasticTBRMPolicy:
    """Policy that samples macro actions from Q and generates payload text."""

    def __init__(
        self,
        model: StochasticTBRMModel,
        schema: ActionSchema,
        config: MacroActionPolicyConfig | None = None,
    ) -> None:
        self.model = model
        self.schema = schema
        self.config = config or MacroActionPolicyConfig()

    def __call__(
        self,
        state_text: str,
        valid_action_types: tuple[MacroAction, ...],
        episode: UserGymEpisodeRecord,
    ) -> str:
        action = self.select_macro_action(state_text, valid_action_types, episode=episode)
        if action == MacroAction.FINISH:
            return self.schema.format(action)

        payload = self.generate_payload(state_text, action, valid_action_types, episode=episode)
        candidate = self._normalize_action_text(action, payload)
        return candidate

    def select_macro_action(
        self,
        state_text: str,
        valid_action_types: Sequence[MacroAction],
        *,
        episode: UserGymEpisodeRecord,
    ) -> MacroAction:
        valid_ids = [UNIVERSAL_ACTION_ORDER.index(action) for action in valid_action_types]
        logits = self.model.macro_action_logits(
            [state_text],
            [valid_ids],
            temperature=self.config.macro_action_temperature,
        )
        action_bias = self._macro_action_bias(state_text, valid_action_types, episode=episode)
        if action_bias is not None:
            logits = logits + action_bias.to(device=logits.device, dtype=logits.dtype)
        if self.config.do_sample:
            selected_id = int(torch.distributions.Categorical(logits=logits[0]).sample().item())
        else:
            selected_id = int(torch.argmax(logits[0]).item())
        return UNIVERSAL_ACTION_ORDER[selected_id]

    def generate_payload(
        self,
        state_text: str,
        macro_action: MacroAction,
        valid_action_types: Sequence[MacroAction],
        *,
        episode: UserGymEpisodeRecord,
    ) -> str:
        prompt = self._build_payload_prompt(
            state_text,
            macro_action,
            valid_action_types,
            episode=episode,
        )
        prompt_text = self._render_generation_prompt(prompt)
        encoded = self.model.tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.model.max_state_length,
        )
        encoded = {key: value.to(self.model.device) for key, value in encoded.items()}
        prompt_length = encoded["input_ids"].shape[1]

        generation_kwargs = dict(
            **encoded,
            max_new_tokens=self.config.max_new_tokens,
            do_sample=self.config.do_sample,
            repetition_penalty=self.config.repetition_penalty,
            pad_token_id=self.model.tokenizer.pad_token_id,
            eos_token_id=self.model.tokenizer.eos_token_id,
        )
        if self.config.do_sample:
            generation_kwargs["temperature"] = self.config.generation_temperature
            generation_kwargs["top_p"] = self.config.top_p

        generation = self.model.backbone.generate(
            **generation_kwargs,
        )
        new_tokens = generation[0][prompt_length:]
        payload = self.model.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return self._cleanup_payload(payload)

    def _build_payload_prompt(
        self,
        state_text: str,
        macro_action: MacroAction,
        valid_action_types: Sequence[MacroAction],
        *,
        episode: UserGymEpisodeRecord,
    ) -> list[dict[str, str]]:
        benchmark_name = episode.benchmark_name
        valid_tags = ", ".join(self.schema.action_to_tag[action] for action in valid_action_types)
        selected_tag = self.schema.action_to_tag[macro_action]
        system_prompt = self._system_prompt_for_benchmark(
            benchmark_name,
            macro_action,
            valid_action_types,
        )
        user_prompt = (
            f"Benchmark: {benchmark_name}\n"
            f"Valid action tags in this state: {valid_tags}\n"
            f"Selected action tag: [{selected_tag}]\n\n"
            f"{state_text}\n\n"
            f"Output only the payload text for [{selected_tag}]."
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _normalize_action_text(self, macro_action: MacroAction, payload: str) -> str:
        if not payload and macro_action == MacroAction.FINISH:
            return self.schema.format(macro_action)

        candidate = payload.strip()
        if candidate.startswith("["):
            try:
                parsed = self.schema.parse(candidate)
                return parsed.normalized_text
            except ValueError:
                pass

        formatted = self.schema.format(macro_action, candidate)
        parsed = self.schema.parse(formatted)
        return parsed.normalized_text

    @staticmethod
    def _cleanup_payload(payload: str) -> str:
        payload = payload.strip()
        if not payload:
            return payload

        lines = [line.strip() for line in payload.splitlines() if line.strip()]
        if not lines:
            return ""

        payload = lines[0]
        payload = re.sub(r"\s+", " ", payload).strip()
        return payload

    def _render_generation_prompt(self, messages: Sequence[dict[str, str]]) -> str:
        if hasattr(self.model.tokenizer, "apply_chat_template"):
            return self.model.tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=True,
            )
        return "\n\n".join(f"{message['role'].upper()}:\n{message['content']}" for message in messages)

    def _system_prompt_for_benchmark(
        self,
        benchmark_name: str,
        macro_action: MacroAction,
        valid_action_types: Sequence[MacroAction],
    ) -> str:
        if benchmark_name.lower() == "intentiongym" and macro_action == MacroAction.ACTION:
            return (
                "You are a focused task-clarification assistant. "
                "Ask exactly one short clarifying question that uncovers one missing requirement. "
                "Prioritize high-value axes such as objective, constraints, timeline, budget, audience, "
                "platform, format, location, resources, or success criteria. "
                "Do not ask compound questions. Do not answer the task. "
                "Do not restate the full problem. Output only the question text ending with a question mark."
            )

        if macro_action == MacroAction.ANSWER:
            return (
                "You are controlling a benchmark agent. "
                "Produce only the final answer payload with no action tag, no commentary, and no surrounding quotes."
            )

        if macro_action == MacroAction.SEARCH:
            return (
                "You are controlling a benchmark agent. "
                "Produce only a concise search query payload with no action tag and no explanation."
            )

        return (
            "You are controlling a benchmark agent. "
            "A macro action type has already been selected. "
            "Output only the payload for that selected action. "
            "Do not emit any bracketed action tag or extra commentary."
        )

    def _macro_action_bias(
        self,
        state_text: str,
        valid_action_types: Sequence[MacroAction],
        *,
        episode: UserGymEpisodeRecord,
    ) -> torch.Tensor | None:
        if episode.benchmark_name.lower() != "intentiongym":
            return None

        if MacroAction.ACTION not in valid_action_types or MacroAction.FINISH not in valid_action_types:
            return None

        observation_fields = self._extract_observation_fields(state_text)
        remaining_missing_details = self._safe_int(observation_fields.get("remaining_missing_details"))
        coverage_ratio = self._safe_float(observation_fields.get("coverage_ratio"))
        step_count = self._safe_int(observation_fields.get("step_count"), default=episode.num_turns)

        bias = torch.zeros((1, len(UNIVERSAL_ACTION_ORDER)), dtype=torch.float32)
        action_index = UNIVERSAL_ACTION_ORDER.index(MacroAction.ACTION)
        finish_index = UNIVERSAL_ACTION_ORDER.index(MacroAction.FINISH)

        if remaining_missing_details is not None and remaining_missing_details <= 0:
            bias[0, finish_index] += 8.0
            bias[0, action_index] -= 8.0
            return bias

        if coverage_ratio is not None and coverage_ratio >= 0.95:
            bias[0, finish_index] += 6.0
            bias[0, action_index] -= 6.0
            return bias

        if step_count <= 1:
            bias[0, action_index] += 8.0
            bias[0, finish_index] -= 8.0
        elif step_count <= 2:
            bias[0, action_index] += 5.0
            bias[0, finish_index] -= 5.0
        elif step_count <= 3:
            bias[0, action_index] += 2.5
            bias[0, finish_index] -= 2.5

        return bias

    @staticmethod
    def _extract_observation_fields(state_text: str) -> dict[str, object]:
        pattern = re.compile(r"\[ObservationFields\]\n(?P<body>.*?)(?:\n\n\[|\Z)", re.DOTALL)
        match = pattern.search(state_text)
        if match is None:
            return {}
        body = match.group("body").strip()
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            return {}
        if not isinstance(payload, dict):
            return {}
        return payload

    @staticmethod
    def _safe_int(value: object, default: int | None = None) -> int | None:
        if value is None:
            return default
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _safe_float(value: object) -> float | None:
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None


def make_rollout_policy(
    model: StochasticTBRMModel,
    schema: ActionSchema,
    config: MacroActionPolicyConfig | None = None,
) -> RolloutPolicy:
    return StochasticTBRMPolicy(model, schema, config=config)
