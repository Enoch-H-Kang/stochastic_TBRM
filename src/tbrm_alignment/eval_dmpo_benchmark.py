"""Evaluate a stochastic-TBRM macro critic on DMPO benchmark environments."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import importlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from types import ModuleType
from typing import TYPE_CHECKING, Any, Iterable

import torch

from .action_schema import (
    MacroAction,
    UNIVERSAL_ACTION_ORDER,
    base_macro_action,
    benchmark_action_schema,
    benchmark_valid_actions,
)
from .dmpo_adapter import infer_dmpo_macro_action
from .dmpo_state_features import (
    augment_dmpo_state_text,
    available_dmpo_macro_actions,
    candidate_conditioned_dmpo_state_text,
    canonical_dmpo_history,
    structured_dmpo_command_candidates,
)
from .environment_actions import (
    commands_by_macro_action,
    executable_commands_for_policy,
    public_environment_commands,
)
from .offline_data import append_trajectory_jsonl
from .paired_eval import generator_endpoint_identity
from .runtime import (
    build_model_from_config,
    dump_json,
    load_yaml_config,
    parse_device_map,
    parse_torch_dtype,
    set_global_seed,
)
from .stochastic_tbrm import TrajectoryExample, TurnTransition
if TYPE_CHECKING:
    from .webshop_click_ranker import WebShopClickRankerModel


@dataclass(frozen=True)
class DMPOEvalConfig:
    benchmark_name: str
    macro_policy: str = "q"
    bc_checkpoint_dir: str | None = None
    macro_action_temperature: float = 1.0
    sample_macro_action: bool = False
    bc_temperature: float = 1.0
    tilt_beta: float = 1.0
    tilt_score: str = "reward"
    gamma: float = 0.8
    max_new_tokens: int = 192
    generation_temperature: float = 0.0
    top_p: float = 1.0
    do_sample: bool = False
    generator_api_base_url: str | None = None
    generator_api_key: str = "EMPTY"
    request_timeout: float = 120.0
    repair_actions: bool = False
    suppress_repeat_clicks: bool = False
    show_product_cards: bool = False
    constrain_webshop_search: bool = False
    mask_noop_click_macro: bool = False
    webshop_mask_unresolved_request_buy: bool = False
    webshop_disable_free_navigation: bool = False
    webshop_click_ranker_checkpoint: str | None = None
    webshop_click_ranker_candidate_batch_size: int = 16
    webshop_click_ranker_macros: tuple[str, ...] = ()
    webshop_click_ranker_candidate_format: str = "raw"
    webshop_click_ranker_expand_products: bool = False
    webshop_buy_confidence_gate: bool = False
    webshop_buy_confidence_margin: float = 0.0
    webshop_macro_abstraction: str = "fine"
    webshop_product_scorer: str = "none"
    webshop_product_scorer_weights: str | None = None
    webshop_product_candidate_limit: int = 10
    webshop_option_scorer: str = "none"
    webshop_mask_completed_option_groups: bool = True
    webshop_augment_state: bool = True
    webshop_state_features: tuple[str, ...] = ("memory",)
    webshop_candidate_conditioned_q: bool = False
    scienceworld_augment_state: bool = False
    scienceworld_state_features: tuple[str, ...] = ("memory",)
    scienceworld_command_executor: bool = False
    scienceworld_mask_unavailable_macros: bool = False
    scienceworld_candidate_conditioned_q: bool = False
    scienceworld_candidate_limit_per_macro: int = 8
    alfworld_augment_state: bool = False
    alfworld_state_features: tuple[str, ...] = ("memory",)
    alfworld_command_executor: bool = False
    alfworld_mask_unavailable_macros: bool = False
    alfworld_candidate_conditioned_q: bool = False
    alfworld_candidate_limit_per_macro: int = 8
    structured_command_selection: str = "generator"
    critic_history_window_messages: int | None = None
    environment_valid_action_constraint: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Training YAML config.")
    parser.add_argument("--checkpoint-dir", required=True, help="Stochastic-TBRM checkpoint.")
    parser.add_argument(
        "--benchmark",
        choices=(
            "webshop",
            "scienceworld",
            "sciworld",
            "scienceworld_refined",
            "sciworld_refined",
            "scienceworld_phase",
            "sciworld_phase",
            "alfworld",
            "alfworld_refined",
            "alfworld_phase",
        ),
        help="Override dataset.benchmark_name from the config.",
    )
    parser.add_argument("--split", default="test", choices=("train", "dev", "test"))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument(
        "--episode-start",
        type=int,
        default=0,
        help="Zero-based task offset used to shard an evaluation without changing task order.",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-dir")
    parser.add_argument(
        "--dmpo-root",
        default="/home/ehwkang/TBRM/benchmark_deps/DMPO",
        help="Path to the cloned swt-user/DMPO repository.",
    )
    parser.add_argument(
        "--generator-model",
        default="Qwen/Qwen3.5-4B",
        help="Causal LM used for the ReAct thought/action payload.",
    )
    parser.add_argument(
        "--generator-api-base-url",
        help="OpenAI-compatible base URL for a served generator, e.g. http://localhost:8000/v1.",
    )
    parser.add_argument("--generator-api-key", default="EMPTY")
    parser.add_argument("--generator-torch-dtype", default="bfloat16")
    parser.add_argument("--generator-device-map", default="auto")
    parser.add_argument(
        "--macro-policy",
        default="q",
        choices=("q", "bc_tilt"),
        help="Macro controller: softmax(Q) or KL-style BC policy tilt.",
    )
    parser.add_argument(
        "--bc-checkpoint-dir",
        help="BC reference checkpoint used when --macro-policy=bc_tilt.",
    )
    parser.add_argument(
        "--bc-temperature",
        type=float,
        default=1.0,
        help="Temperature for the BC reference policy logits in bc_tilt mode.",
    )
    parser.add_argument(
        "--tilt-beta",
        type=float,
        default=1.0,
        help="Multiplier on the TBRM score in bc_tilt mode.",
    )
    parser.add_argument(
        "--tilt-score",
        default="reward",
        choices=("reward", "q"),
        help="TBRM score used for bc_tilt: induced reward Q-gamma*xi or Q.",
    )
    parser.add_argument("--macro-action-temperature", type=float, default=1.0)
    parser.add_argument(
        "--argmax-macro-action",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use deterministic argmax macro actions instead of sampling from softmax(Q).",
    )
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--generation-temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--request-timeout", type=float, default=120.0)
    parser.add_argument(
        "--offline-trajectory-file",
        help="Optional JSONL path for saving online rollouts in stochastic-TBRM training format.",
    )
    parser.add_argument(
        "--repair-actions",
        action="store_true",
        help="Opt in to state-aware fallback repair for invalid or macro-mismatched actions.",
    )
    parser.add_argument(
        "--suppress-repeat-clicks",
        action="store_true",
        help="Diagnostic WebShop option: suppress a repeated click if it left the observation unchanged.",
    )
    parser.add_argument(
        "--show-product-cards",
        action="store_true",
        help="Diagnostic WebShop option: add product titles and prices to constrained click choices.",
    )
    parser.add_argument(
        "--constrain-webshop-search",
        action="store_true",
        help="Use a deterministic instruction-derived WebShop search query for the search macro.",
    )
    parser.add_argument(
        "--mask-noop-click-macro",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "WebShop option: if a product-page click left the observation unchanged "
            "and Buy Now is available, mask the click macro on the next decision."
        ),
    )
    parser.add_argument(
        "--webshop-mask-unresolved-request-buy",
        action="store_true",
        help=(
            "On WebShop product pages, remove buy from valid macro actions when "
            "the instruction appears to request an option value that is missing or mismatched."
        ),
    )
    parser.add_argument(
        "--webshop-disable-free-navigation",
        action="store_true",
        help=(
            "Remove ordinary click_navigation from WebShop fine-macro action choices. "
            "Internal pending-product navigation remains available."
        ),
    )
    parser.add_argument(
        "--webshop-click-ranker-checkpoint",
        help="Optional concrete WebShop click-action ranker checkpoint.",
    )
    parser.add_argument(
        "--webshop-click-ranker-candidate-batch-size",
        type=int,
        default=16,
        help="Number of click candidates scored per ranker forward chunk.",
    )
    parser.add_argument(
        "--webshop-click-ranker-macros",
        default="",
        help=(
            "Comma-separated click macros handled by the ranker. Empty or 'all' "
            "means every WebShop click macro."
        ),
    )
    parser.add_argument(
        "--webshop-click-ranker-candidate-format",
        choices=("raw", "product_card", "typed_option", "product_card_typed_option"),
        default="raw",
        help="Candidate feature text passed to the WebShop click ranker.",
    )
    parser.add_argument(
        "--webshop-click-ranker-expand-products",
        action="store_true",
        help=(
            "For click_product, rank products from the expanded search result set "
            "and navigate to the selected ASIN if it is not on the current page."
        ),
    )
    parser.add_argument(
        "--webshop-buy-confidence-gate",
        action="store_true",
        help=(
            "Before executing buy, use a click_option ranker to correct missing or "
            "lower-scored selected option values."
        ),
    )
    parser.add_argument(
        "--webshop-buy-confidence-margin",
        type=float,
        default=0.0,
        help="Minimum ranker-score margin required to replace an already selected option.",
    )
    parser.add_argument(
        "--webshop-macro-abstraction",
        choices=("coarse", "fine"),
        default="fine",
        help="Use the original WebShop macros or split click into product/option/navigation/info macros.",
    )
    parser.add_argument(
        "--webshop-product-scorer",
        choices=("none", "structured", "linear"),
        default="none",
        help="Candidate-conditioned product scorer used only for WebShop click_product ASIN choices.",
    )
    parser.add_argument(
        "--webshop-product-scorer-weights",
        help="JSON weights for --webshop-product-scorer=linear.",
    )
    parser.add_argument(
        "--webshop-product-candidate-limit",
        type=int,
        default=10,
        help=(
            "Maximum WebShop product candidates scored for click_product. Values above "
            "the visible page use the environment search engine and navigate to the "
            "selected candidate when necessary."
        ),
    )
    parser.add_argument(
        "--webshop-option-scorer",
        choices=("none", "structured"),
        default="none",
        help="Candidate-conditioned option scorer used for WebShop click_option values.",
    )
    parser.add_argument(
        "--webshop-mask-completed-option-groups",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "When an option group already has a selected value, remove that group from "
            "click_option candidates so the macro controller can terminate with buy."
        ),
    )
    parser.add_argument(
        "--webshop-augment-state",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Add structured WebShop memory fields to the critic state.",
    )
    parser.add_argument(
        "--webshop-state-features",
        default="memory",
        help=(
            "Comma-separated structured state features used with --webshop-augment-state. "
            "Supported values: memory, candidate_actions, buy_readiness."
        ),
    )
    parser.add_argument(
        "--webshop-candidate-conditioned-q",
        action="store_true",
        help="Select exact WebShop candidates by evaluating Q on state plus CandidateAction.",
    )
    parser.add_argument(
        "--scienceworld-augment-state",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Add structured ScienceWorld memory fields to the critic state.",
    )
    parser.add_argument(
        "--scienceworld-state-features",
        default="memory",
        help="Comma-separated ScienceWorld state features: memory, candidate_actions.",
    )
    parser.add_argument(
        "--scienceworld-command-executor",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Choose concrete ScienceWorld commands from structured macro candidates.",
    )
    parser.add_argument(
        "--scienceworld-mask-unavailable-macros",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Mask ScienceWorld macros without a structured command candidate.",
    )
    parser.add_argument(
        "--scienceworld-candidate-conditioned-q",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Select exact ScienceWorld commands by evaluating Q on state plus CandidateAction.",
    )
    parser.add_argument(
        "--scienceworld-candidate-limit-per-macro",
        type=int,
        default=8,
        help="Maximum structured ScienceWorld commands scored for each macro.",
    )
    parser.add_argument(
        "--alfworld-augment-state",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Add structured ALFWorld memory fields to the critic state.",
    )
    parser.add_argument(
        "--alfworld-state-features",
        default="memory",
        help="Comma-separated ALFWorld state features: memory, candidate_actions.",
    )
    parser.add_argument(
        "--alfworld-command-executor",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Choose concrete ALFWorld commands from structured macro candidates.",
    )
    parser.add_argument(
        "--alfworld-mask-unavailable-macros",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Mask ALFWorld macros without a structured command candidate.",
    )
    parser.add_argument(
        "--alfworld-candidate-conditioned-q",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Select exact ALFWorld commands by evaluating Q on state plus CandidateAction.",
    )
    parser.add_argument(
        "--alfworld-candidate-limit-per-macro",
        type=int,
        default=8,
        help="Maximum structured ALFWorld commands scored for each macro.",
    )
    parser.add_argument(
        "--structured-command-selection",
        choices=("generator", "first"),
        default="generator",
        help=(
            "For ScienceWorld/ALFWorld structured command execution, either ask the "
            "generator to choose among candidates or take the first target-ranked candidate."
        ),
    )
    parser.add_argument(
        "--critic-history-window-messages",
        type=int,
        help=(
            "Keep the live task plus this many recent messages in critic state; "
            "the generator still receives the full environment history."
        ),
    )
    parser.add_argument(
        "--environment-valid-action-constraint",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Mask macros and realize the selected macro using executable commands "
            "published by the current environment state."
        ),
    )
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
        bc_reference_model=None,
        webshop_click_ranker: "WebShopClickRankerModel | None" = None,
    ) -> None:
        self.model = model
        self.bc_reference_model = bc_reference_model
        self.webshop_click_ranker = webshop_click_ranker
        self.benchmark_name = _display_benchmark(benchmark_name)
        self.config = config
        self.generator_model_name = generator_model_name
        self.generator_model = None
        self.generator_tokenizer = None
        self.current_task_id: str | None = None
        self.last_decision: dict[str, Any] = {}
        self.environment_valid_commands: tuple[str, ...] | None = None
        self.webshop_product_catalog: dict[str, Any] = {}
        self.webshop_product_prices: dict[str, float] = {}
        self.webshop_search_engine: Any | None = None
        self.webshop_product_scorer_weights = _load_webshop_product_scorer_weights(
            self.config.webshop_product_scorer_weights
        )
        self.webshop_pending_product_target: str | None = None
        self.webshop_pending_product_query: str | None = None
        self.webshop_pending_product_pages_advanced: int = 0
        if self.config.generator_api_base_url is None:
            self.generator_model, self.generator_tokenizer = self._load_generator(
                generator_model_name,
                torch_dtype=generator_torch_dtype,
                device_map=generator_device_map,
            )

    def start_episode(self, *, task_id: str | None = None) -> None:
        self.current_task_id = task_id
        self.last_decision = {}
        self.webshop_pending_product_target = None
        self.webshop_pending_product_query = None
        self.webshop_pending_product_pages_advanced = 0
        self.environment_valid_commands = None

    def set_environment_valid_commands(self, commands: Iterable[str] | None) -> None:
        """Publish current-state executable commands to the macro controller."""

        self.environment_valid_commands = (
            None
            if commands is None
            else executable_commands_for_policy(commands)
        )

    def __call__(self, history: list[dict[str, str]]) -> str:
        state_text = self._render_state(history)
        valid_macro_actions = self._state_valid_macro_actions(history)
        candidate_response = self._webshop_candidate_conditioned_response(
            state_text,
            history,
            valid_macro_actions=valid_macro_actions,
        )
        if candidate_response is None:
            candidate_response = self._structured_candidate_conditioned_response(
                state_text,
                history,
                valid_macro_actions=valid_macro_actions,
            )
        if candidate_response is not None:
            macro_action, response, policy_debug, execution_debug = candidate_response
            response = self._cleanup_response(response)
            response, repair_reason = self._ensure_action(response, macro_action, history)
            self.last_decision = {
                "macro_action": macro_action.value,
                "valid_macro_actions": [action.value for action in valid_macro_actions],
                "response_action": _extract_action_or_none(response),
                "response_source": "candidate_conditioned_q",
                **policy_debug,
                **execution_debug,
            }
            if repair_reason is not None:
                issue_key = "action_repair" if self.config.repair_actions else "action_issue"
                self.last_decision[issue_key] = repair_reason
            return response

        macro_action, policy_debug = self._select_macro_action(
            state_text,
            valid_macro_actions=valid_macro_actions,
        )
        buy_override = self._webshop_buy_confidence_override(
            macro_action,
            history,
        )
        if buy_override is not None:
            original_macro_action = macro_action
            macro_action, response, response_source, execution_debug = buy_override
            policy_debug = {
                **policy_debug,
                "original_macro_action": original_macro_action.value,
                "buy_confidence_overrode_macro": True,
            }
        else:
            response, response_source, execution_debug = self._schema_constrained_response(
                macro_action,
                history,
            )
        if response is None:
            response = self._generate_response(history, macro_action)
        response = self._cleanup_response(response)
        response, repair_reason = self._ensure_action(response, macro_action, history)
        self.last_decision = {
            "macro_action": macro_action.value,
            "valid_macro_actions": [action.value for action in valid_macro_actions],
            "response_action": _extract_action_or_none(response),
            "response_source": response_source,
            **policy_debug,
            **execution_debug,
        }
        if repair_reason is not None:
            issue_key = "action_repair" if self.config.repair_actions else "action_issue"
            self.last_decision[issue_key] = repair_reason
        return response

    def _structured_candidate_conditioned_response(
        self,
        state_text: str,
        history: list[dict[str, str]],
        *,
        valid_macro_actions: Iterable[MacroAction],
    ) -> tuple[MacroAction, str, dict[str, Any], dict[str, Any]] | None:
        config_name = _config_name(self.benchmark_name)
        if config_name in {"scienceworld", "sciworld"}:
            if not self.config.scienceworld_candidate_conditioned_q:
                return None
            limit_per_macro = self.config.scienceworld_candidate_limit_per_macro
        elif config_name == "alfworld":
            if not self.config.alfworld_candidate_conditioned_q:
                return None
            limit_per_macro = self.config.alfworld_candidate_limit_per_macro
        else:
            return None

        candidates: list[tuple[MacroAction, str]] = []
        environment_commands = (
            self._environment_commands_by_macro(history)
            if self.config.environment_valid_action_constraint
            else None
        )
        for macro_action in valid_macro_actions:
            if environment_commands is not None:
                commands = _rank_environment_commands(
                    history,
                    environment_commands.get(macro_action, ()),
                    limit=max(1, limit_per_macro),
                )
            elif "phase" in self.benchmark_name.lower():
                commands = _phase_aligned_structured_commands(
                    self.benchmark_name,
                    macro_action,
                    history,
                    limit=max(1, limit_per_macro),
                )
            else:
                commands = structured_dmpo_command_candidates(
                    self.benchmark_name,
                    macro_action,
                    history,
                    limit=max(1, limit_per_macro),
                )
            for command in commands:
                candidates.append((macro_action, command))
        if not candidates:
            return None

        candidate_state_texts = [
            candidate_conditioned_dmpo_state_text(
                state_text,
                macro_action=macro_action,
                action_text=action_text,
            )
            for macro_action, action_text in candidates
        ]
        action_ids = torch.tensor(
            [UNIVERSAL_ACTION_ORDER.index(macro_action) for macro_action, _ in candidates],
            dtype=torch.long,
            device=self.model.device,
        )
        with torch.inference_mode():
            q_values = self.model.selected_q_values(candidate_state_texts, action_ids).float()
        selected_index = int(torch.argmax(q_values).item())
        selected_macro, selected_action = candidates[selected_index]
        top_indices = torch.argsort(q_values, descending=True)[: min(20, len(candidates))]
        top_q = {
            f"{candidates[int(index)][0].value}:{candidates[int(index)][1]}": float(
                q_values[int(index)].detach().cpu()
            )
            for index in top_indices
        }
        response = (
            "Thought: I will take the highest-value available structured command.\n"
            f"Action: {selected_action}"
        )
        return (
            selected_macro,
            response,
            {
                "candidate_conditioned_q_values_top": top_q,
                "candidate_conditioned_q_selected_index": selected_index,
            },
            {
                "candidate_conditioned_action_count": len(candidates),
                "candidate_conditioned_candidate_limit_per_macro": limit_per_macro,
                "structured_command_choice": selected_action,
            },
        )

    def _webshop_candidate_conditioned_response(
        self,
        state_text: str,
        history: list[dict[str, str]],
        *,
        valid_macro_actions: Iterable[MacroAction],
    ) -> tuple[MacroAction, str, dict[str, Any], dict[str, Any]] | None:
        if (
            _config_name(self.benchmark_name) != "webshop"
            or not self.config.webshop_candidate_conditioned_q
        ):
            return None

        critic_history = self._critic_history(history)
        latest_user = _latest_user_content(critic_history)
        candidates = self._webshop_q_candidate_actions(
            critic_history,
            latest_user,
            valid_macro_actions=valid_macro_actions,
        )
        if not candidates:
            return None

        candidate_state_texts = [
            _candidate_conditioned_webshop_state_text(
                state_text,
                macro_action=macro_action,
                action_text=action_text,
            )
            for macro_action, action_text in candidates
        ]
        action_ids = torch.tensor(
            [UNIVERSAL_ACTION_ORDER.index(macro_action) for macro_action, _ in candidates],
            dtype=torch.long,
            device=self.model.device,
        )
        with torch.inference_mode():
            q_values = self.model.selected_q_values(candidate_state_texts, action_ids)
        selected_index = int(torch.argmax(q_values).item())
        selected_macro, selected_action = candidates[selected_index]
        q_debug = {
            f"{macro.value}:{action}": float(value.detach().cpu())
            for (macro, action), value in zip(candidates, q_values, strict=False)
        }
        response = (
            "Thought: I will take the highest-value available WebShop action.\n"
            f"Action: {selected_action}"
        )
        return (
            selected_macro,
            response,
            {
                "candidate_conditioned_q_values": q_debug,
                "candidate_conditioned_q_selected_index": selected_index,
            },
            {
                "click_candidate_count": sum(
                    1 for macro_action, _ in candidates if _is_webshop_click_macro(macro_action)
                ),
                "candidate_conditioned_action_count": len(candidates),
                "click_choice": selected_action,
            },
        )

    def _webshop_q_candidate_actions(
        self,
        critic_history: list[dict[str, str]],
        latest_user: str,
        *,
        valid_macro_actions: Iterable[MacroAction],
    ) -> list[tuple[MacroAction, str]]:
        actions: list[tuple[MacroAction, str]] = []
        for macro_action in valid_macro_actions:
            if macro_action == MacroAction.SEARCH:
                actions.append((macro_action, f"search[{_webshop_search_query(latest_user)}]"))
            elif macro_action == MacroAction.BUY:
                if _webshop_has_buy_now(latest_user):
                    actions.append((macro_action, "click[Buy Now]"))
            elif macro_action == MacroAction.CLICK_OPTION:
                for candidate in self._webshop_option_candidates(critic_history, latest_user):
                    actions.append((macro_action, f"click[{candidate}]"))
            elif _is_webshop_click_macro(macro_action):
                for candidate in _webshop_click_candidates_for_macro(latest_user, macro_action):
                    actions.append((macro_action, f"click[{candidate}]"))
        return actions

    def _select_macro_action(
        self,
        state_text: str,
        *,
        valid_macro_actions: Iterable[MacroAction] | None = None,
    ) -> tuple[MacroAction, dict[str, Any]]:
        valid_actions = tuple(valid_macro_actions or benchmark_valid_actions(self.benchmark_name))
        valid_ids = [UNIVERSAL_ACTION_ORDER.index(action) for action in valid_actions]
        if max(valid_ids, default=-1) >= self.model.num_actions:
            raise RuntimeError(
                "Checkpoint action head is too small for the selected action abstraction: "
                f"head_size={self.model.num_actions}, max_valid_id={max(valid_ids)}."
            )
        with torch.inference_mode():
            q_raw = self.model.q_values([state_text])[0]
            q_logits = self._mask_logits(
                q_raw / max(self.config.macro_action_temperature, 1e-6),
                valid_ids,
            )
            policy_logits = q_logits
            debug_values: dict[str, dict[str, float] | str | float] = {
                "q_values": self._values_for_actions(q_raw, valid_ids),
            }

            if self.config.macro_policy == "bc_tilt":
                if self.bc_reference_model is None:
                    raise RuntimeError("--macro-policy=bc_tilt requires --bc-checkpoint-dir.")
                bc_logits = self.bc_reference_model.macro_action_logits(
                    [state_text],
                    [valid_ids],
                    temperature=self.config.bc_temperature,
                )[0].float()
                bc_log_policy = torch.log_softmax(bc_logits, dim=-1).to(q_raw.dtype)
                tilt_scores = self._tilt_scores(state_text, q_raw, valid_ids)
                policy_logits = bc_log_policy + self.config.tilt_beta * tilt_scores
                policy_logits = self._mask_logits(policy_logits, valid_ids)
                debug_values.update(
                    {
                        "bc_log_policy": self._values_for_actions(bc_log_policy, valid_ids),
                        "tilt_scores": self._values_for_actions(tilt_scores, valid_ids),
                        "tilt_beta": self.config.tilt_beta,
                        "tilt_score": self.config.tilt_score,
                    }
                )

            if self.config.sample_macro_action:
                selected_id = int(
                    torch.distributions.Categorical(logits=policy_logits).sample().item()
                )
            else:
                selected_id = int(torch.argmax(policy_logits).item())
            debug_values["policy_logits"] = self._values_for_actions(policy_logits, valid_ids)
        return UNIVERSAL_ACTION_ORDER[selected_id], debug_values

    def _tilt_scores(
        self,
        state_text: str,
        q_raw: torch.Tensor,
        valid_ids: list[int],
    ) -> torch.Tensor:
        if self.config.tilt_score == "q":
            return self._mask_logits(q_raw, valid_ids)
        xi_raw = self.model.xi_values([state_text], detach_encoder=True)[0]
        return self._mask_logits(q_raw - self.config.gamma * xi_raw, valid_ids)

    def _mask_logits(self, values: torch.Tensor, valid_ids: list[int]) -> torch.Tensor:
        mask = torch.zeros_like(values, dtype=torch.bool)
        mask[valid_ids] = True
        return values.masked_fill(~mask, torch.finfo(values.dtype).min)

    @staticmethod
    def _values_for_actions(values: torch.Tensor, valid_ids: list[int]) -> dict[str, float]:
        return {
            UNIVERSAL_ACTION_ORDER[index].value: float(values[index].detach().cpu())
            for index in valid_ids
        }

    def _state_valid_macro_actions(self, history: list[dict[str, str]]) -> tuple[MacroAction, ...]:
        benchmark_actions = benchmark_valid_actions(self.benchmark_name)
        if self.config.environment_valid_action_constraint:
            grouped_commands = self._environment_commands_by_macro(history)
            if grouped_commands:
                available_actions = tuple(
                    action for action in benchmark_actions if grouped_commands.get(action)
                )
                if (
                    _config_name(self.benchmark_name) in {"scienceworld", "sciworld"}
                    and "phase" in self.benchmark_name.lower()
                    and self.config.scienceworld_mask_unavailable_macros
                ):
                    return _scienceworld_progress_available_actions(
                        history,
                        available_actions,
                    )
                return available_actions
        config_name = _config_name(self.benchmark_name)
        if config_name in {"scienceworld", "sciworld"}:
            if self.config.scienceworld_mask_unavailable_macros:
                return available_dmpo_macro_actions(
                    self.benchmark_name,
                    history,
                    benchmark_actions,
                )
            return benchmark_actions
        if config_name == "alfworld":
            if self.config.alfworld_mask_unavailable_macros:
                if "phase" in self.benchmark_name.lower():
                    aligned_actions = tuple(
                        action
                        for action in benchmark_actions
                        if _phase_aligned_structured_commands(
                            self.benchmark_name,
                            action,
                            history,
                            limit=1,
                        )
                    )
                    productive_actions = tuple(
                        action
                        for action in aligned_actions
                        if action != MacroAction.AW_RECOVER
                    )
                    return productive_actions or aligned_actions or benchmark_actions
                return available_dmpo_macro_actions(
                    self.benchmark_name,
                    history,
                    benchmark_actions,
                )
            return benchmark_actions

        critic_history = self._critic_history(history)
        latest_user = _latest_user_content(critic_history)

        if _is_webshop_search_page(latest_user):
            return (MacroAction.SEARCH,)

        if self.config.webshop_macro_abstraction == "fine":
            if (
                self.webshop_pending_product_target
                and _is_webshop_results_page(latest_user)
                and (
                    self.webshop_pending_product_target
                    in {candidate.upper() for candidate in _webshop_result_click_candidates(latest_user)}
                    or (
                        "Next >" in _webshop_all_click_candidates(latest_user)
                        and self.webshop_pending_product_pages_advanced
                        < _webshop_navigation_budget(self.config.webshop_product_candidate_limit)
                    )
                )
            ):
                return (MacroAction.CLICK_PRODUCT,)

            actions = [MacroAction.SEARCH]
            for action in (
                MacroAction.CLICK_PRODUCT,
                MacroAction.CLICK_OPTION,
                MacroAction.CLICK_NAVIGATION,
                MacroAction.CLICK_INFO,
            ):
                if (
                    action == MacroAction.CLICK_NAVIGATION
                    and self.config.webshop_disable_free_navigation
                ):
                    continue
                if action == MacroAction.CLICK_OPTION:
                    candidates = self._webshop_option_candidates(
                        critic_history,
                        latest_user,
                    )
                else:
                    candidates = _webshop_click_candidates_for_macro(latest_user, action)
                if candidates:
                    actions.append(action)
            if _webshop_has_buy_now(latest_user) and not self._webshop_buy_masked_by_request(
                critic_history,
                latest_user,
            ):
                actions.append(MacroAction.BUY)
            return tuple(actions)

        actions = [MacroAction.SEARCH, MacroAction.CLICK]
        if _webshop_has_buy_now(latest_user):
            actions.append(MacroAction.BUY)
        if (
            self.config.mask_noop_click_macro
            and MacroAction.CLICK in actions
            and MacroAction.BUY in actions
            and _webshop_noop_click_values(critic_history)
        ):
            actions = [action for action in actions if action != MacroAction.CLICK]
        return tuple(action for action in actions if action in benchmark_actions)


    def _schema_constrained_response(
        self,
        macro_action: MacroAction,
        history: list[dict[str, str]],
    ) -> tuple[str | None, str, dict[str, Any]]:
        if self.config.environment_valid_action_constraint:
            response = self._environment_constrained_response(macro_action, history)
            if response[0] is not None:
                return response
        config_name = _config_name(self.benchmark_name)
        if config_name in {"scienceworld", "sciworld"}:
            if self.config.scienceworld_command_executor:
                return self._structured_command_response(macro_action, history)
            return None, "generator", {}
        if config_name == "alfworld":
            if self.config.alfworld_command_executor:
                return self._structured_command_response(macro_action, history)
            return None, "generator", {}
        if config_name != "webshop":
            return None, "generator", {}

        critic_history = self._critic_history(history)
        latest_user = _latest_user_content(critic_history)
        if macro_action == MacroAction.SEARCH and self.config.constrain_webshop_search:
            query = _webshop_search_query(latest_user)
            return (
                f"Thought: I will search for the requested product.\nAction: search[{query}]",
                "deterministic",
                {"search_query": query},
            )
        if macro_action == MacroAction.BUY:
            if not _webshop_has_buy_now(latest_user):
                return None, "generator", {}
            return (
                "Thought: I will complete the purchase.\nAction: click[Buy Now]",
                "deterministic",
                {},
            )
        if _is_webshop_click_macro(macro_action):
            return self._webshop_constrained_click_response(
                critic_history,
                latest_user,
                macro_action=macro_action,
            )
        return None, "generator", {}

    def _environment_commands_by_macro(
        self,
        history: list[dict[str, str]],
    ) -> dict[MacroAction, tuple[str, ...]]:
        if self.environment_valid_commands is None:
            return {}
        return commands_by_macro_action(
            self.benchmark_name,
            self.environment_valid_commands,
            history=history,
        )

    def _environment_constrained_response(
        self,
        macro_action: MacroAction,
        history: list[dict[str, str]],
    ) -> tuple[str | None, str, dict[str, Any]]:
        all_candidates = self._environment_commands_by_macro(history).get(macro_action, ())
        limit = (
            self.config.scienceworld_candidate_limit_per_macro
            if _config_name(self.benchmark_name) in {"scienceworld", "sciworld"}
            else self.config.alfworld_candidate_limit_per_macro
        )
        candidates = list(
            _rank_environment_commands(history, all_candidates, limit=max(1, limit))
        )
        debug: dict[str, Any] = {
            "environment_valid_command_count": len(self.environment_valid_commands or ()),
            "environment_macro_candidate_count": len(all_candidates),
            "environment_macro_shortlist_count": len(candidates),
        }
        if not candidates:
            return None, "generator", debug
        if len(candidates) == 1:
            selected = candidates[0]
            debug["environment_command_choice"] = selected
            return (
                f"Thought: I will execute an available command of the selected type.\nAction: {selected}",
                "environment_valid_actions",
                debug,
            )
        if self.config.structured_command_selection == "first":
            selected = candidates[0]
            debug["environment_command_choice"] = selected
            return (
                f"Thought: I will execute the first available command of the selected type.\nAction: {selected}",
                "environment_valid_actions_first",
                debug,
            )

        selection_prompt = _structured_command_selection_prompt(
            self.benchmark_name,
            macro_action,
            history,
            candidates,
        )
        raw_choice = self._generate_text(
            [
                {
                    "role": "system",
                    "content": (
                        "Choose one executable environment command from the candidate list. "
                        "Return only the candidate number or exact command text."
                    ),
                },
                {"role": "user", "content": selection_prompt},
            ],
            max_new_tokens=32,
        )
        raw_choice = self._cleanup_response(raw_choice)
        selected = _parse_structured_command_choice(raw_choice, candidates)
        debug["environment_command_choice_raw"] = raw_choice
        if selected is None:
            # Preserve executability even when the selector violates its output schema.
            selected = candidates[0]
            source = "environment_valid_actions_fallback"
            debug["environment_command_choice_issue"] = "invalid_candidate_choice"
        else:
            source = "environment_valid_actions_generator"
        debug["environment_command_choice"] = selected
        return (
            f"Thought: I will execute an available command of the selected type.\nAction: {selected}",
            source,
            debug,
        )

    def _structured_command_response(
        self,
        macro_action: MacroAction,
        history: list[dict[str, str]],
    ) -> tuple[str | None, str, dict[str, Any]]:
        limit = (
            self.config.scienceworld_candidate_limit_per_macro
            if _config_name(self.benchmark_name) in {"scienceworld", "sciworld"}
            else self.config.alfworld_candidate_limit_per_macro
        )
        candidates = (
            _phase_aligned_structured_commands(
                self.benchmark_name,
                macro_action,
                history,
                limit=max(1, limit),
            )
            if "phase" in self.benchmark_name.lower()
            else structured_dmpo_command_candidates(
                self.benchmark_name,
                macro_action,
                history,
            )
        )
        debug: dict[str, Any] = {
            "structured_command_candidate_count": len(candidates),
        }
        if not candidates:
            return None, "generator", debug
        if len(candidates) == 1:
            selected = candidates[0]
            debug["structured_command_choice"] = selected
            return (
                f"Thought: I will execute the selected command type.\nAction: {selected}",
                "structured_executor",
                debug,
            )

        if self.config.structured_command_selection == "first":
            selected = candidates[0]
            debug["structured_command_choice"] = selected
            return (
                f"Thought: I will execute the first target-ranked structured command.\nAction: {selected}",
                "structured_executor_first",
                debug,
            )

        selection_prompt = _structured_command_selection_prompt(
            self.benchmark_name,
            macro_action,
            history,
            candidates,
        )
        raw_choice = self._generate_text(
            [
                {
                    "role": "system",
                    "content": (
                        "Choose one valid environment command from the candidate list. "
                        "Return only the candidate number or the command text."
                    ),
                },
                {
                    "role": "user",
                    "content": selection_prompt,
                },
            ],
            max_new_tokens=32,
        )
        raw_choice = self._cleanup_response(raw_choice)
        selected = _parse_structured_command_choice(raw_choice, candidates)
        source = "structured_executor_generator"
        debug["structured_command_choice_raw"] = raw_choice
        if selected is None:
            selected = candidates[0]
            source = "structured_executor_fallback"
            debug["structured_command_choice_issue"] = "invalid_candidate_choice"
        debug["structured_command_choice"] = selected
        return (
            f"Thought: I will execute the selected command type.\nAction: {selected}",
            source,
            debug,
        )

    def _webshop_constrained_click_response(
        self,
        critic_history: list[dict[str, str]],
        latest_user: str,
        *,
        macro_action: MacroAction = MacroAction.CLICK,
    ) -> tuple[str | None, str, dict[str, Any]]:
        suppressed_values = (
            _webshop_noop_click_values(critic_history)
            if self.config.suppress_repeat_clicks
            else set()
        )
        candidates = _webshop_click_candidates_for_macro(
            latest_user,
            macro_action,
            suppress_values=suppressed_values,
        )
        if macro_action == MacroAction.CLICK_OPTION:
            candidates = self._webshop_option_candidates(
                critic_history,
                latest_user,
                suppress_values=suppressed_values,
            )
        debug: dict[str, Any] = {
            "click_candidate_count": len(candidates),
            "click_suppressed_count": len(suppressed_values),
        }
        if suppressed_values:
            debug["click_suppressed_values"] = sorted(suppressed_values)
        if not candidates:
            return None, "generator", debug

        if len(candidates) == 1:
            selected = candidates[0]
            debug["click_choice"] = selected
            return (
                f"Thought: I will click the selected page option.\nAction: click[{selected}]",
                "deterministic",
                debug,
            )

        if (
            self.config.webshop_product_scorer in {"structured", "linear"}
            and macro_action == MacroAction.CLICK_PRODUCT
            and _is_webshop_results_page(latest_user)
        ):
            pending_response = self._webshop_pending_product_response(
                latest_user,
                candidates,
                debug,
            )
            if pending_response is not None:
                return pending_response

            visible_candidates = list(candidates)
            candidates, expansion_debug = self._webshop_product_candidates_for_ranking(
                critic_history,
                latest_user,
                visible_candidates,
            )
            debug.update(expansion_debug)
            selected, scorer_debug = _rank_webshop_product_candidates_structured(
                latest_user,
                candidates,
                self.webshop_product_catalog,
                self.webshop_product_prices,
                scorer=self.config.webshop_product_scorer,
                weights=self.webshop_product_scorer_weights,
            )
            debug.update(scorer_debug)
            debug["click_choice"] = selected
            if selected.upper() not in {candidate.upper() for candidate in visible_candidates}:
                navigation_response = self._webshop_start_product_navigation(
                    selected,
                    latest_user,
                    debug,
                )
                if navigation_response is not None:
                    return navigation_response
                selected, visible_scorer_debug = _rank_webshop_product_candidates_structured(
                    latest_user,
                    visible_candidates,
                    self.webshop_product_catalog,
                    self.webshop_product_prices,
                    scorer=self.config.webshop_product_scorer,
                    weights=self.webshop_product_scorer_weights,
                )
                debug["product_navigation_fallback"] = "visible_candidate"
                debug["click_choice"] = selected
                debug["visible_product_scorer_scores"] = visible_scorer_debug.get(
                    "product_scorer_scores",
                    {},
                )
            return (
                f"Thought: I will click the selected product.\nAction: click[{selected}]",
                f"product_scorer_{self.config.webshop_product_scorer}",
                debug,
            )

        if (
            self.config.webshop_option_scorer == "structured"
            and macro_action == MacroAction.CLICK_OPTION
        ):
            selected, scorer_debug = _rank_webshop_option_candidates_structured(
                latest_user,
                candidates,
                critic_history,
            )
            debug.update(scorer_debug)
            debug["click_choice"] = selected
            return (
                f"Thought: I will click the selected option.\nAction: click[{selected}]",
                "option_scorer_structured",
                debug,
            )

        if self._webshop_click_ranker_enabled(macro_action):
            visible_candidates = list(candidates)
            if (
                self.config.webshop_click_ranker_expand_products
                and macro_action == MacroAction.CLICK_PRODUCT
                and _is_webshop_results_page(latest_user)
            ):
                pending_response = self._webshop_pending_product_response(
                    latest_user,
                    visible_candidates,
                    debug,
                    source_prefix="click_ranker",
                )
                if pending_response is not None:
                    return pending_response

                candidates, expansion_debug = self._webshop_product_candidates_for_ranking(
                    critic_history,
                    latest_user,
                    visible_candidates,
                )
                debug.update(expansion_debug)

            selected, ranker_debug = self._rank_webshop_click_candidates(
                critic_history,
                latest_user,
                candidates,
                macro_action=macro_action,
            )
            debug.update(ranker_debug)
            debug["click_choice"] = selected
            if (
                self.config.webshop_click_ranker_expand_products
                and macro_action == MacroAction.CLICK_PRODUCT
                and selected.upper() not in {candidate.upper() for candidate in visible_candidates}
            ):
                navigation_response = self._webshop_start_product_navigation(
                    selected,
                    latest_user,
                    debug,
                    source_prefix="click_ranker",
                )
                if navigation_response is not None:
                    return navigation_response
                selected = visible_candidates[0]
                debug["product_navigation_fallback"] = "visible_candidate"
                debug["click_choice"] = selected
            return (
                f"Thought: I will click the selected page option.\nAction: click[{selected}]",
                "click_ranker",
                debug,
            )

        selection_prompt = _webshop_click_selection_prompt(
            latest_user,
            candidates,
            show_product_cards=self.config.show_product_cards,
        )
        raw_choice = self._generate_text(
            [
                {
                    "role": "system",
                    "content": (
                        "You choose one WebShop clickable value. "
                        "Return only one candidate value or its number."
                    ),
                },
                {
                    "role": "user",
                    "content": selection_prompt,
                },
            ],
            max_new_tokens=32,
        )
        raw_choice = self._cleanup_response(raw_choice)
        selected = _parse_webshop_click_choice(raw_choice, candidates)
        source = "constrained_generator"
        debug["click_choice_raw"] = raw_choice
        if selected is None:
            selected = candidates[0]
            source = "constrained_fallback"
            debug["click_choice_issue"] = "invalid_candidate_choice"
        debug["click_choice"] = selected
        return (
            f"Thought: I will click the selected page option.\nAction: click[{selected}]",
            source,
            debug,
        )

    def _webshop_product_candidates_for_ranking(
        self,
        critic_history: list[dict[str, str]],
        latest_user: str,
        visible_candidates: list[str],
    ) -> tuple[list[str], dict[str, Any]]:
        limit = max(len(visible_candidates), int(self.config.webshop_product_candidate_limit))
        debug: dict[str, Any] = {
            "product_candidate_visible_count": len(visible_candidates),
            "product_candidate_limit": limit,
        }
        if limit <= len(visible_candidates) or self.webshop_search_engine is None:
            return visible_candidates, debug

        query = (
            self.webshop_pending_product_query
            or _webshop_last_search_query(critic_history)
            or _webshop_search_query(latest_user)
        )
        debug["product_search_query"] = query
        expanded: list[str] = []
        try:
            hits = self.webshop_search_engine.search(query, k=limit)
            for hit in hits:
                doc = self.webshop_search_engine.doc(hit.docid)
                raw = json.loads(doc.raw())
                asin = str(raw.get("id") or "").upper()
                if _ASIN_RE.fullmatch(asin):
                    expanded.append(asin)
        except Exception as exc:  # noqa: BLE001
            debug["product_candidate_expansion_error"] = str(exc)

        candidates = _dedupe_preserve_order([*expanded, *visible_candidates])
        if not candidates:
            candidates = visible_candidates
        debug["product_candidate_expanded_count"] = len(candidates)
        debug["product_candidate_visible_asins"] = visible_candidates[:10]
        return candidates[:limit], debug

    def _webshop_pending_product_response(
        self,
        latest_user: str,
        visible_candidates: list[str],
        debug: dict[str, Any],
        *,
        source_prefix: str = "product_scorer",
    ) -> tuple[str | None, str, dict[str, Any]] | None:
        target = self.webshop_pending_product_target
        if not target:
            return None

        visible_asins = {candidate.upper() for candidate in visible_candidates}
        debug["pending_product_target"] = target
        debug["pending_product_pages_advanced"] = self.webshop_pending_product_pages_advanced
        if target in visible_asins:
            self.webshop_pending_product_target = None
            self.webshop_pending_product_query = None
            self.webshop_pending_product_pages_advanced = 0
            debug["click_choice"] = target
            return (
                f"Thought: I will click the selected product.\nAction: click[{target}]",
                f"{source_prefix}_structured",
                debug,
            )

        if (
            "Next >" in _webshop_all_click_candidates(latest_user)
            and self.webshop_pending_product_pages_advanced
            < _webshop_navigation_budget(self.config.webshop_product_candidate_limit)
        ):
            self.webshop_pending_product_pages_advanced += 1
            debug["click_choice"] = "Next >"
            debug["product_navigation_target"] = target
            return (
                "Thought: I will move to the result page containing the selected product.\n"
                "Action: click[Next >]",
                f"{source_prefix}_navigation",
                debug,
            )

        self.webshop_pending_product_target = None
        self.webshop_pending_product_query = None
        self.webshop_pending_product_pages_advanced = 0
        debug["product_navigation_issue"] = "target_not_reachable"
        return None

    def _webshop_start_product_navigation(
        self,
        selected: str,
        latest_user: str,
        debug: dict[str, Any],
        *,
        source_prefix: str = "product_scorer",
    ) -> tuple[str | None, str, dict[str, Any]] | None:
        if "Next >" not in _webshop_all_click_candidates(latest_user):
            debug["product_navigation_issue"] = "selected_product_not_visible_no_next"
            return None
        self.webshop_pending_product_target = selected.upper()
        self.webshop_pending_product_query = str(debug.get("product_search_query") or "")
        self.webshop_pending_product_pages_advanced = 1
        debug["product_navigation_target"] = self.webshop_pending_product_target
        debug["click_choice"] = "Next >"
        return (
            "Thought: I will move to the result page containing the selected product.\n"
            "Action: click[Next >]",
            f"{source_prefix}_navigation",
            debug,
        )

    def _webshop_option_candidates(
        self,
        critic_history: list[dict[str, str]],
        latest_user: str,
        *,
        suppress_values: set[str] | None = None,
    ) -> list[str]:
        if not self.config.webshop_mask_completed_option_groups:
            return _webshop_click_candidates_for_macro(
                latest_user,
                MacroAction.CLICK_OPTION,
                suppress_values=suppress_values,
            )
        candidates = _webshop_available_option_candidates(
            latest_user,
            critic_history,
            suppress_values=suppress_values,
        )
        if self.config.webshop_mask_unresolved_request_buy:
            candidates = _dedupe_preserve_order(
                [
                    *candidates,
                    *self._webshop_mismatched_request_option_candidates(
                        critic_history,
                        latest_user,
                        suppress_values=suppress_values,
                    ),
                ]
            )
        return candidates

    def _webshop_buy_masked_by_request(
        self,
        critic_history: list[dict[str, str]],
        latest_user: str,
    ) -> bool:
        if (
            not self.config.webshop_mask_unresolved_request_buy
            or _webshop_page_type(latest_user) != "product"
            or not _webshop_has_buy_now(latest_user)
        ):
            return False
        return any(
            item["requested"] and item["status"] in {"missing", "mismatched"}
            for item in _webshop_request_option_summaries(
                latest_user,
                critic_history,
                _webshop_instruction(latest_user),
            )
        )

    def _webshop_mismatched_request_option_candidates(
        self,
        critic_history: list[dict[str, str]],
        latest_user: str,
        *,
        suppress_values: set[str] | None = None,
    ) -> list[str]:
        summaries = _webshop_request_option_summaries(
            latest_user,
            critic_history,
            _webshop_instruction(latest_user),
        )
        mismatched_groups = {
            str(item["group"])
            for item in summaries
            if item["requested"] and item["status"] == "mismatched"
        }
        if not mismatched_groups:
            return []
        suppress_values = suppress_values or set()
        candidates: list[str] = []
        for group_name, values in _webshop_product_option_groups(latest_user).items():
            if group_name not in mismatched_groups:
                continue
            for value in values:
                if _normalize_webshop_click_value(value) in suppress_values:
                    continue
                candidates.append(value)
        return candidates

    def _webshop_click_ranker_enabled(self, macro_action: MacroAction) -> bool:
        if self.webshop_click_ranker is None:
            return False
        enabled_macros = set(self.config.webshop_click_ranker_macros)
        return not enabled_macros or macro_action.value in enabled_macros

    def _rank_webshop_click_candidates(
        self,
        critic_history: list[dict[str, str]],
        latest_user: str,
        candidates: list[str],
        *,
        macro_action: MacroAction,
    ) -> tuple[str, dict[str, Any]]:
        scores = self._score_webshop_click_candidates(
            latest_user,
            candidates,
            macro_action=macro_action,
        )
        selected_index = int(torch.argmax(scores).item())
        top_indices = torch.argsort(scores, descending=True)[: min(10, len(candidates))]
        return candidates[selected_index], {
            "click_ranker_scores": {
                candidates[int(index)]: float(scores[int(index)].detach().cpu())
                for index in top_indices
            },
            "click_ranker_selected_index": selected_index,
            "click_ranker_macro": macro_action.value,
            "click_ranker_candidate_format": self.config.webshop_click_ranker_candidate_format,
        }

    def _score_webshop_click_candidates(
        self,
        latest_user: str,
        candidates: list[str],
        *,
        macro_action: MacroAction,
    ) -> torch.Tensor:
        if self.webshop_click_ranker is None:
            raise RuntimeError("WebShop click ranker is not loaded.")
        batch_size = max(1, int(self.config.webshop_click_ranker_candidate_batch_size))
        score_chunks: list[torch.Tensor] = []
        candidate_texts = [
            self._webshop_ranker_candidate_text(
                latest_user,
                macro_action,
                candidate,
            )
            for candidate in candidates
        ]
        with torch.inference_mode():
            for start in range(0, len(candidates), batch_size):
                chunk = candidates[start : start + batch_size]
                text_chunk = candidate_texts[start : start + batch_size]
                score_chunks.append(
                    self.webshop_click_ranker.score_click_candidates(
                        latest_user,
                        chunk,
                        candidate_texts=text_chunk,
                    )
                )
        return torch.cat(score_chunks, dim=0).float()

    def _webshop_ranker_candidate_text(
        self,
        latest_user: str,
        macro_action: MacroAction,
        candidate: str,
    ) -> str:
        product_title = ""
        product_price = ""
        if macro_action == MacroAction.CLICK_PRODUCT:
            product = self.webshop_product_catalog.get(candidate.upper())
            if isinstance(product, dict):
                product_title = str(product.get("name") or "")
                product_price = str(product.get("pricing") or "")
            if not product_price:
                price = self.webshop_product_prices.get(candidate.upper())
                if price is not None:
                    product_price = f"${price:.2f}"
        from .webshop_click_ranker import format_webshop_ranker_candidate_text

        return format_webshop_ranker_candidate_text(
            latest_user,
            macro_action,
            candidate,
            candidate_format=self.config.webshop_click_ranker_candidate_format,
            product_title=product_title,
            product_price=product_price,
        )

    def _webshop_buy_confidence_override(
        self,
        macro_action: MacroAction,
        history: list[dict[str, str]],
    ) -> tuple[MacroAction, str, str, dict[str, Any]] | None:
        if (
            macro_action != MacroAction.BUY
            or not self.config.webshop_buy_confidence_gate
            or not self._webshop_click_ranker_enabled(MacroAction.CLICK_OPTION)
            or _config_name(self.benchmark_name) != "webshop"
        ):
            return None

        critic_history = self._critic_history(history)
        latest_user = _latest_user_content(critic_history)
        if not _webshop_has_buy_now(latest_user):
            return None

        option_groups = _webshop_product_option_groups(latest_user)
        if not option_groups:
            return None

        selected_groups = _webshop_selected_option_groups(latest_user, critic_history)
        margin = float(self.config.webshop_buy_confidence_margin)
        group_debug: dict[str, Any] = {}
        best_override: tuple[float, str, str, str] | None = None
        for group_name, values in option_groups.items():
            candidates = _dedupe_preserve_order(values)
            if not candidates:
                continue
            scores = self._score_webshop_click_candidates(
                latest_user,
                candidates,
                macro_action=MacroAction.CLICK_OPTION,
            )
            top_index = int(torch.argmax(scores).item())
            top_value = candidates[top_index]
            top_score = float(scores[top_index].detach().cpu())
            selected_value = selected_groups.get(group_name)
            selected_score = None
            if selected_value is not None:
                selected_key = _normalize_webshop_click_value(selected_value)
                selected_index = next(
                    (
                        index
                        for index, candidate in enumerate(candidates)
                        if _normalize_webshop_click_value(candidate) == selected_key
                    ),
                    None,
                )
                if selected_index is not None:
                    selected_score = float(scores[selected_index].detach().cpu())
            group_debug[group_name] = {
                "top_value": top_value,
                "top_score": top_score,
                "selected_value": selected_value,
                "selected_score": selected_score,
            }

            if selected_value is None:
                score_gap = top_score
                reason = "missing_group"
            elif _normalize_webshop_click_value(top_value) != _normalize_webshop_click_value(
                selected_value
            ):
                score_gap = top_score - (selected_score if selected_score is not None else 0.0)
                reason = "higher_scored_option"
                if score_gap < margin:
                    continue
            else:
                continue

            if best_override is None or score_gap > best_override[0]:
                best_override = (score_gap, top_value, group_name, reason)

        if best_override is None:
            return None

        score_gap, selected, group_name, reason = best_override
        return (
            MacroAction.CLICK_OPTION,
            f"Thought: I will correct the selected product option before buying.\nAction: click[{selected}]",
            "buy_confidence_gate",
            {
                "buy_confidence_group_scores": group_debug,
                "buy_confidence_selected_group": group_name,
                "buy_confidence_choice": selected,
                "buy_confidence_score_gap": score_gap,
                "buy_confidence_reason": reason,
            },
        )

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
        return self._generate_text(messages)

    def _generate_text(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int | None = None,
    ) -> str:
        if self.config.generator_api_base_url is not None:
            return self._generate_response_via_api(messages, max_tokens=max_new_tokens)

        prompt = self._render_generation_prompt(messages)
        if self.generator_tokenizer is None or self.generator_model is None:
            raise RuntimeError("Local generator was not loaded.")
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
            max_new_tokens=max_new_tokens or self.config.max_new_tokens,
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

    def _generate_response_via_api(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
    ) -> str:
        import httpx

        assert self.config.generator_api_base_url is not None
        url = f"{self.config.generator_api_base_url.rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.config.generator_api_key:
            headers["Authorization"] = f"Bearer {self.config.generator_api_key}"
        payload = {
            "model": self.generator_model_name,
            "messages": messages,
            "max_tokens": max_tokens or self.config.max_new_tokens,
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

    def _system_prompt(self, macro_action: MacroAction) -> str:
        command_rule = _command_rule(self.benchmark_name, macro_action)
        return (
            "You are controlling a ReAct-style language agent. "
            "A macro action has already been selected by a critic. "
            f"The Action line must satisfy this rule: {command_rule}. "
            "Do not mention the macro action. Do not output observations."
        )

    def _render_state(self, history: list[dict[str, str]]) -> str:
        critic_history = self._critic_history(history)
        memory_history = canonical_dmpo_history(history)
        valid_actions = ", ".join(
            action.value for action in benchmark_valid_actions(self.benchmark_name)
        )
        sections = [
            ("Benchmark", self.benchmark_name),
            ("TaskId", self.current_task_id or "<unknown>"),
            ("TurnIndex", str(_count_react_actions(memory_history))),
            ("ValidActions", valid_actions),
            ("History", self._render_conversation(critic_history) or "<empty>"),
        ]
        state_text = "\n\n".join(f"[{title}]\n{content}" for title, content in sections)
        if _config_name(self.benchmark_name) == "webshop" and self.config.webshop_augment_state:
            return _augment_webshop_state_text(
                state_text,
                features=self.config.webshop_state_features,
            )
        if (
            _config_name(self.benchmark_name) in {"scienceworld", "sciworld"}
            and self.config.scienceworld_augment_state
        ):
            return augment_dmpo_state_text(
                self.benchmark_name,
                state_text,
                features=self.config.scienceworld_state_features,
                history=memory_history,
            )
        if _config_name(self.benchmark_name) == "alfworld" and self.config.alfworld_augment_state:
            return augment_dmpo_state_text(
                self.benchmark_name,
                state_text,
                features=self.config.alfworld_state_features,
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
        while "<think>" in response and "</think>" in response:
            before, rest = response.split("<think>", 1)
            _, after = rest.split("</think>", 1)
            response = (before + after).strip()
        for stop in ("\nObservation:", "\nTask:", "\n---"):
            if stop in response:
                response = response.split(stop, 1)[0].strip()
        return response

    def _ensure_action(
        self,
        response: str,
        macro_action: MacroAction,
        history: list[dict[str, str]],
    ) -> tuple[str, str | None]:
        if "Action:" not in response:
            if not self.config.repair_actions:
                return response, "missing_action"
            return (
                _fallback_response(self.benchmark_name, macro_action, history),
                "missing_action",
            )
        action_text = _extract_action(response)
        try:
            inferred = infer_dmpo_macro_action(
                self.benchmark_name,
                action_text,
                history=history,
            )
        except ValueError:
            if not self.config.repair_actions:
                return response, "invalid_action"
            return (
                _fallback_response(self.benchmark_name, macro_action, history),
                "invalid_action",
            )
        if (
            _config_name(self.benchmark_name) == "webshop"
            and self.config.webshop_macro_abstraction == "fine"
            and _is_webshop_click_macro(macro_action)
        ):
            inferred = _webshop_refined_action_for_command(action_text, history)
        if inferred != macro_action and base_macro_action(inferred) != base_macro_action(macro_action):
            if (
                _config_name(self.benchmark_name) == "webshop"
                and macro_action == MacroAction.CLICK_PRODUCT
                and inferred == MacroAction.CLICK_NAVIGATION
                and self.webshop_pending_product_target
                and _normalize_webshop_click_value(action_text.removeprefix("click[").rstrip("]"))
                == "next >"
            ):
                return response, None
            if not self.config.repair_actions:
                return response, f"macro_mismatch:{inferred.value}"
            return (
                _fallback_response(self.benchmark_name, macro_action, history),
                f"macro_mismatch:{inferred.value}",
            )
        if _config_name(self.benchmark_name) == "webshop" and not _is_webshop_env_action_available(
            action_text,
            history,
        ):
            if not self.config.repair_actions:
                return response, "unavailable_action"
            return (
                _fallback_response(self.benchmark_name, macro_action, history),
                "unavailable_action",
            )
        return response, None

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


def _scienceworld_progress_available_actions(
    history: list[dict[str, str]],
    available_actions: Iterable[MacroAction],
) -> tuple[MacroAction, ...]:
    """Apply phase preconditions derived only from public interaction history.

    Successful ScienceWorld demonstrations always establish the room state with
    an exploration action before targeting, collecting, operating, or placing.
    Enforcing that episode-start precondition prevents a valid but unrelated
    object command from terminating a task before the agent has inspected or
    navigated the environment. Later phase choices remain entirely critic
    controlled.
    """

    actions = tuple(available_actions)
    live_history = canonical_dmpo_history(history)
    has_executed_action = any(
        item.get("role") == "assistant"
        and _extract_action_or_none(str(item.get("content", ""))) is not None
        for item in live_history
    )
    if has_executed_action:
        return actions
    explore = tuple(action for action in actions if action == MacroAction.SW_EXPLORE)
    return explore or actions


def run_episode(
    task,
    agent,
    env_config: dict[str, Any],
    *,
    collect_trajectory: bool = False,
    episode_index: int = 0,
    source_split: str | None = None,
):
    env_class = env_config.pop("_env_class", None)
    if env_class is None:
        import eval_agent.envs as envs

        env_class = getattr(envs, env_config["env_class"])
    env = env_class(task, **env_config)
    if hasattr(agent, "start_episode"):
        agent.start_episode(task_id=str(task.task_id))
    _, state = env.reset()
    decisions: list[dict[str, Any]] = []
    transitions: list[TurnTransition] = []
    while not state.finished:
        try:
            if (
                getattr(
                    getattr(agent, "config", None),
                    "environment_valid_action_constraint",
                    False,
                )
                and hasattr(agent, "set_environment_valid_commands")
            ):
                agent.set_environment_valid_commands(public_environment_commands(env))
            history_before = [dict(item) for item in state.history]
            state_text = agent._render_state(history_before) if collect_trajectory else ""
            valid_action_ids = (
                _macro_action_ids(agent._state_valid_macro_actions(history_before))
                if collect_trajectory
                else ()
            )
            llm_output = agent(state.history)
            decision = dict(getattr(agent, "last_decision", {}))
            decisions.append(decision)
            _, next_state = env.step(llm_output)
            if collect_trajectory:
                if (
                    getattr(
                        getattr(agent, "config", None),
                        "environment_valid_action_constraint",
                        False,
                    )
                    and hasattr(agent, "set_environment_valid_commands")
                ):
                    agent.set_environment_valid_commands(public_environment_commands(env))
                transitions.append(
                    _online_transition_from_step(
                        agent,
                        task=task,
                        episode_index=episode_index,
                        turn_index=len(transitions),
                        state_text=state_text,
                        history_before=history_before,
                        history_after=[dict(item) for item in next_state.history],
                        valid_action_ids=valid_action_ids,
                        decision=decision,
                        llm_output=llm_output,
                        next_state=next_state,
                        source_split=source_split,
                    )
                )
            state = next_state
        except Exception as exc:  # noqa: BLE001
            state.success = False
            state.finished = True
            state.terminate_reason = f"agent_error: {exc}"
            break

    trajectory = None
    if collect_trajectory:
        reward = 0.0 if state.reward is None else float(state.reward)
        trajectory = TrajectoryExample(
            benchmark_name=agent.benchmark_name,
            episode_id=f"{_config_name(agent.benchmark_name)}-online-{episode_index:05d}",
            task_id=str(task.task_id),
            transitions=tuple(transitions),
            trajectory_label=reward,
            total_reward=reward,
            success=bool(state.success),
        )
    return state, decisions, trajectory


def load_dmpo_task_setup(
    dmpo_root: Path,
    benchmark_name: str,
    split: str,
    *,
    part_num: int = 1,
    part_idx: int = -1,
):
    # ALFWorld >=0.4 switched from eager class exports to get_environment().
    # The vendored DMPO task wrapper still accesses AlfredTWEnv on the package,
    # so expose the new API under the legacy name before importing that wrapper.
    import alfworld.agents.environment as alfworld_envs

    if not hasattr(alfworld_envs, "AlfredTWEnv") and hasattr(alfworld_envs, "get_environment"):
        alfworld_envs.AlfredTWEnv = alfworld_envs.get_environment("AlfredTWEnv")

    import eval_agent.tasks as tasks

    config_name = _config_name(benchmark_name)
    task_config_name = "sciworld" if config_name == "scienceworld" else config_name
    with (dmpo_root / "eval_agent" / "configs" / "task" / f"{task_config_name}.json").open(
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
    all_tasks, total_tasks = task_class.load_tasks(split, part_num=part_num, part_idx=part_idx)
    env_config["_env_class"] = _load_dmpo_env_class(dmpo_root, env_config["env_class"])
    return all_tasks, total_tasks, env_config


def _load_dmpo_env_class(dmpo_root: Path, class_name: str):
    """Load one DMPO wrapper without importing its eager all-benchmark package.

    DMPO's ``eval_agent.envs.__init__`` imports WebShop even for ScienceWorld
    and ALFWorld, which otherwise forces the entire WebShop dependency stack.
    """

    module_names = {
        "SciWorldEnv": "sciworld_env",
        "AlfWorldEnv": "alfworld_env",
        "WebShopEnv": "webshop_env",
    }
    module_name = module_names[class_name]
    package_name = "eval_agent.envs"
    package_dir = dmpo_root / "eval_agent/envs"
    package = sys.modules.get(package_name)
    if package is None:
        package = ModuleType(package_name)
        package.__path__ = [str(package_dir)]  # type: ignore[attr-defined]
        package.__package__ = package_name
        sys.modules[package_name] = package
        base_spec = importlib.util.spec_from_file_location(
            f"{package_name}.base", package_dir / "base.py"
        )
        if base_spec is None or base_spec.loader is None:
            raise ImportError(f"Unable to load DMPO environment base from {package_dir}")
        base_module = importlib.util.module_from_spec(base_spec)
        sys.modules[base_spec.name] = base_module
        base_spec.loader.exec_module(base_module)
        package.BaseEnv = base_module.BaseEnv  # type: ignore[attr-defined]
    module = importlib.import_module(f"{package_name}.{module_name}")
    return getattr(module, class_name)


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


def validate_checkpoint_eval_contract(checkpoint_dir: Path, benchmark_name: str) -> None:
    """Reject checkpoints whose macro semantics cannot match this evaluation."""

    metadata_path = checkpoint_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Checkpoint metadata not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    trained_benchmark = str(metadata.get("benchmark", "")).strip()
    if not trained_benchmark:
        raise ValueError(f"Checkpoint metadata lacks benchmark: {metadata_path}")
    expected_schema = benchmark_action_schema(benchmark_name).name
    try:
        trained_schema = benchmark_action_schema(trained_benchmark).name
    except KeyError as exc:
        raise ValueError(
            f"Checkpoint benchmark {trained_benchmark!r} has no known action schema."
        ) from exc
    if trained_schema != expected_schema:
        raise ValueError(
            f"Checkpoint was trained for {trained_benchmark}, but evaluation uses "
            f"{_display_benchmark(benchmark_name)}."
        )
    if "phase" in expected_schema:
        dataset_summary = metadata.get("dataset_summary")
        if not isinstance(dataset_summary, dict):
            raise ValueError("Phase checkpoint lacks its audited dataset summary.")
        outcomes = dataset_summary.get("outcome_histogram")
        if not isinstance(outcomes, dict) or len(outcomes) < 2:
            raise ValueError("Phase checkpoint was not trained on outcome-diverse replay.")
        source_hashes = dataset_summary.get("source_sha256")
        if not isinstance(source_hashes, dict) or not source_hashes:
            raise ValueError("Phase checkpoint lacks replay input hashes.")
    expected_order = [action.value for action in UNIVERSAL_ACTION_ORDER]
    recorded_order = metadata.get("universal_action_order")
    if "phase" in expected_schema and recorded_order is None:
        raise ValueError("Phase checkpoint lacks the universal action ordering.")
    if recorded_order is not None and list(recorded_order) != expected_order:
        raise ValueError("Checkpoint universal action ordering differs from this checkout.")
    required_action_id = max(
        UNIVERSAL_ACTION_ORDER.index(action)
        for action in benchmark_valid_actions(benchmark_name)
    )
    if int(metadata.get("num_actions", 0)) <= required_action_id:
        raise ValueError(
            f"Checkpoint action head cannot score {_display_benchmark(benchmark_name)} actions."
        )


def _attach_webshop_product_catalog(
    agent: StochasticTBRMDMPOAgent,
    env_config: dict[str, Any],
) -> None:
    if (
        _config_name(agent.benchmark_name) != "webshop"
        or (
            agent.config.webshop_product_scorer == "none"
            and not agent.config.webshop_click_ranker_expand_products
        )
    ):
        return

    env = env_config.get("env")
    server = getattr(env, "server", None)
    product_item_dict = getattr(server, "product_item_dict", None)
    product_prices = getattr(server, "product_prices", None)
    search_engine = getattr(server, "search_engine", None)
    if isinstance(product_item_dict, dict):
        agent.webshop_product_catalog = {
            str(asin).upper(): product for asin, product in product_item_dict.items()
        }
    if isinstance(product_prices, dict):
        agent.webshop_product_prices = {
            str(asin).upper(): float(price) for asin, price in product_prices.items()
        }
    if search_engine is not None:
        agent.webshop_search_engine = search_engine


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
    ).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    validate_checkpoint_eval_contract(
        Path(args.checkpoint_dir).expanduser().resolve(),
        benchmark_name,
    )

    model = build_model_from_config(config, checkpoint_dir=args.checkpoint_dir)
    model.eval()
    bc_reference_model = None
    if args.macro_policy == "bc_tilt":
        if not args.bc_checkpoint_dir:
            raise ValueError("--macro-policy=bc_tilt requires --bc-checkpoint-dir.")
        bc_reference_model = build_model_from_config(config, checkpoint_dir=args.bc_checkpoint_dir)
        bc_reference_model.eval()

    webshop_click_ranker = None
    if args.webshop_click_ranker_checkpoint:
        from .webshop_click_ranker import WebShopClickRankerModel

        model_cfg = config.get("model", {})
        webshop_click_ranker = WebShopClickRankerModel.from_checkpoint(
            args.webshop_click_ranker_checkpoint,
            torch_dtype=parse_torch_dtype(model_cfg.get("torch_dtype", "bfloat16")),
            device_map=parse_device_map(model_cfg.get("device_map", "auto")),
            trust_remote_code=bool(model_cfg.get("trust_remote_code", True)),
        )
        webshop_click_ranker.eval()

    agent = StochasticTBRMDMPOAgent(
        model,
        benchmark_name=benchmark_name,
        generator_model_name=args.generator_model,
        generator_torch_dtype=parse_torch_dtype(args.generator_torch_dtype),
        generator_device_map=parse_device_map(args.generator_device_map),
        config=DMPOEvalConfig(
            benchmark_name=_display_benchmark(benchmark_name),
            macro_policy=args.macro_policy,
            bc_checkpoint_dir=(
                str(Path(args.bc_checkpoint_dir).expanduser().resolve())
                if args.bc_checkpoint_dir
                else None
            ),
            macro_action_temperature=args.macro_action_temperature,
            sample_macro_action=not args.argmax_macro_action,
            bc_temperature=args.bc_temperature,
            tilt_beta=args.tilt_beta,
            tilt_score=args.tilt_score,
            gamma=float(config.get("training", {}).get("gamma", 0.8)),
            max_new_tokens=args.max_new_tokens,
            generation_temperature=args.generation_temperature,
            top_p=args.top_p,
            do_sample=args.do_sample,
            generator_api_base_url=args.generator_api_base_url,
            generator_api_key=args.generator_api_key,
            request_timeout=args.request_timeout,
            repair_actions=args.repair_actions,
            suppress_repeat_clicks=args.suppress_repeat_clicks,
            show_product_cards=args.show_product_cards,
            constrain_webshop_search=args.constrain_webshop_search,
            mask_noop_click_macro=args.mask_noop_click_macro,
            webshop_mask_unresolved_request_buy=args.webshop_mask_unresolved_request_buy,
            webshop_disable_free_navigation=args.webshop_disable_free_navigation,
            webshop_click_ranker_checkpoint=(
                str(Path(args.webshop_click_ranker_checkpoint).expanduser().resolve())
                if args.webshop_click_ranker_checkpoint
                else None
            ),
            webshop_click_ranker_candidate_batch_size=args.webshop_click_ranker_candidate_batch_size,
            webshop_click_ranker_macros=_parse_webshop_click_ranker_macros(
                args.webshop_click_ranker_macros
            ),
            webshop_click_ranker_candidate_format=args.webshop_click_ranker_candidate_format,
            webshop_click_ranker_expand_products=args.webshop_click_ranker_expand_products,
            webshop_buy_confidence_gate=args.webshop_buy_confidence_gate,
            webshop_buy_confidence_margin=args.webshop_buy_confidence_margin,
            webshop_macro_abstraction=args.webshop_macro_abstraction,
            webshop_product_scorer=args.webshop_product_scorer,
            webshop_product_scorer_weights=(
                str(Path(args.webshop_product_scorer_weights).expanduser().resolve())
                if args.webshop_product_scorer_weights
                else None
            ),
            webshop_product_candidate_limit=args.webshop_product_candidate_limit,
            webshop_option_scorer=args.webshop_option_scorer,
            webshop_mask_completed_option_groups=args.webshop_mask_completed_option_groups,
            webshop_augment_state=args.webshop_augment_state,
            webshop_state_features=_parse_webshop_state_features(args.webshop_state_features),
            webshop_candidate_conditioned_q=args.webshop_candidate_conditioned_q,
            scienceworld_augment_state=args.scienceworld_augment_state,
            scienceworld_state_features=_parse_state_features(args.scienceworld_state_features),
            scienceworld_command_executor=args.scienceworld_command_executor,
            scienceworld_mask_unavailable_macros=args.scienceworld_mask_unavailable_macros,
            scienceworld_candidate_conditioned_q=args.scienceworld_candidate_conditioned_q,
            scienceworld_candidate_limit_per_macro=args.scienceworld_candidate_limit_per_macro,
            alfworld_augment_state=args.alfworld_augment_state,
            alfworld_state_features=_parse_state_features(args.alfworld_state_features),
            alfworld_command_executor=args.alfworld_command_executor,
            alfworld_mask_unavailable_macros=args.alfworld_mask_unavailable_macros,
            alfworld_candidate_conditioned_q=args.alfworld_candidate_conditioned_q,
            alfworld_candidate_limit_per_macro=args.alfworld_candidate_limit_per_macro,
            structured_command_selection=args.structured_command_selection,
            critic_history_window_messages=args.critic_history_window_messages,
            environment_valid_action_constraint=args.environment_valid_action_constraint,
        ),
        bc_reference_model=bc_reference_model,
        webshop_click_ranker=webshop_click_ranker,
    )

    records: list[dict[str, Any]] = []
    endpoint_identity = (
        generator_endpoint_identity(
            args.generator_api_base_url,
            api_key=args.generator_api_key,
            timeout=min(args.request_timeout, 10.0),
        )
        if args.generator_api_base_url
        else None
    )
    if endpoint_identity is not None and endpoint_identity.get("id") != args.generator_model:
        raise ValueError(
            f"Generator endpoint serves {endpoint_identity.get('id')!r}, "
            f"but --generator-model is {args.generator_model!r}."
        )
    records_path = output_dir / "episodes.jsonl"
    trajectory_path = (
        Path(args.offline_trajectory_file).expanduser().resolve()
        if args.offline_trajectory_file
        else None
    )
    if trajectory_path is not None:
        trajectory_path.parent.mkdir(parents=True, exist_ok=True)
        trajectory_path.open("w", encoding="utf-8").close()
    try:
        import os

        os.chdir(dmpo_root)
        tasks_iter, total_tasks, env_config = load_dmpo_task_setup(
            dmpo_root,
            benchmark_name,
            args.split,
        )
        _attach_webshop_product_catalog(agent, env_config)
        with records_path.open("w", encoding="utf-8") as handle:
            for episode_index, task in enumerate(tasks_iter):
                if episode_index < args.episode_start:
                    continue
                if episode_index >= args.episode_start + args.episodes:
                    break
                state, decisions, trajectory = run_episode(
                    task,
                    agent,
                    dict(env_config),
                    collect_trajectory=args.offline_trajectory_file is not None,
                    episode_index=episode_index,
                    source_split=args.split,
                )
                if trajectory is not None:
                    assert trajectory_path is not None
                    append_trajectory_jsonl(trajectory_path, trajectory)
                record = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "benchmark": _display_benchmark(benchmark_name),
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
            "episode_start": args.episode_start,
            "episodes_completed": len(records),
            "seed": seed,
            "generator_endpoint": endpoint_identity,
            "evaluation_contract": {
                "environment_benchmark": _display_benchmark(_config_name(benchmark_name)),
                "action_schema": benchmark_action_schema(benchmark_name).name,
                "split": args.split,
                "episode_start": args.episode_start,
                "episodes_requested": args.episodes,
                "episodes_completed": len(records),
                "seed": seed,
                "generator_model": args.generator_model,
                "max_new_tokens": args.max_new_tokens,
                "generation_temperature": args.generation_temperature,
                "top_p": args.top_p,
                "do_sample": args.do_sample,
                "environment_valid_action_constraint": args.environment_valid_action_constraint,
                "environment_command_limit": (
                    args.scienceworld_candidate_limit_per_macro
                    if _config_name(benchmark_name) in {"scienceworld", "sciworld"}
                    else args.alfworld_candidate_limit_per_macro
                ),
                "action_interface": (
                    "scienceworld_public_environment_commands"
                    if args.environment_valid_action_constraint
                    else (
                        "alfworld_observation_derived_candidates"
                        if (
                            _config_name(benchmark_name) == "alfworld"
                            and args.alfworld_command_executor
                            and args.alfworld_mask_unavailable_macros
                        )
                        else "generator_free_text"
                    )
                ),
            },
            "policy": asdict(agent.config),
            "summary": summarize(records),
        },
)


def _macro_action_ids(actions: Iterable[MacroAction]) -> tuple[int, ...]:
    return tuple(UNIVERSAL_ACTION_ORDER.index(action) for action in actions)


def _online_transition_from_step(
    agent,
    *,
    task,
    episode_index: int,
    turn_index: int,
    state_text: str,
    history_before: list[dict[str, str]],
    history_after: list[dict[str, str]],
    valid_action_ids: tuple[int, ...],
    decision: dict[str, Any],
    llm_output: str,
    next_state,
    source_split: str | None = None,
) -> TurnTransition:
    selected_macro_action = MacroAction(str(decision["macro_action"]))
    action_payload = _extract_action_or_none(llm_output) or ""
    macro_action = selected_macro_action
    macro_inference_issue = None
    if action_payload:
        try:
            macro_action = infer_dmpo_macro_action(
                agent.benchmark_name,
                action_payload,
                history=history_before,
            )
        except ValueError as exc:
            macro_inference_issue = str(exc)
    executed_action_id = UNIVERSAL_ACTION_ORDER.index(macro_action)
    if executed_action_id not in valid_action_ids:
        valid_action_ids = (*valid_action_ids, executed_action_id)
    next_valid_action_ids = (
        ()
        if bool(next_state.finished)
        else _macro_action_ids(agent._state_valid_macro_actions(history_after))
    )
    step_reward = 0.0
    if bool(next_state.finished) and next_state.reward is not None:
        step_reward = float(next_state.reward)

    return TurnTransition(
        benchmark_name=agent.benchmark_name,
        episode_id=f"{_config_name(agent.benchmark_name)}-online-{episode_index:05d}",
        task_id=str(task.task_id),
        turn_index=turn_index,
        state_text=state_text,
        next_state_text=agent._render_state(history_after),
        action_type=macro_action,
        action_id=UNIVERSAL_ACTION_ORDER.index(macro_action),
        action_text=llm_output,
        action_payload_text=action_payload,
        valid_action_ids=valid_action_ids,
        next_valid_action_ids=next_valid_action_ids,
        reward=step_reward,
        done=bool(next_state.finished),
        metadata={
            "source": "online_rollout",
            "task_id": str(task.task_id),
            "response_action": decision.get("response_action"),
            "response_source": decision.get("response_source"),
            "selected_macro_action": selected_macro_action.value,
            "executed_macro_action": macro_action.value,
            "macro_action_mismatch": macro_action != selected_macro_action,
            "macro_inference_issue": macro_inference_issue,
            "source_split": source_split,
            "task_game_file": (
                str(task.game_file) if getattr(task, "game_file", None) is not None else None
            ),
        },
    )


def _extract_action(response: str) -> str:
    marker = response.split("Action:", 1)[1].strip()
    return next((line.strip() for line in marker.splitlines() if line.strip()), "")


def _extract_action_or_none(response: str) -> str | None:
    if "Action:" not in response:
        return None
    action = _extract_action(response)
    return action or None


def _count_react_actions(history: Iterable[dict[str, str]]) -> int:
    return sum(
        1
        for item in history
        if item.get("role") == "assistant" and "Action:" in item.get("content", "")
    )


def _latest_user_content(history: Iterable[dict[str, str]]) -> str:
    latest = ""
    for item in history:
        if item.get("role") == "user":
            latest = item.get("content", "")
    return latest


def _looks_like_webshop_preamble(history: list[dict[str, str]]) -> bool:
    if len(history) < 2:
        return False
    first, second = history[0], history[1]
    return (
        first.get("role") == "user"
        and "You are web shopping." in first.get("content", "")
        and second.get("role") == "assistant"
        and second.get("content", "").strip().lower() == "ok"
    )


def _augment_webshop_state_text(
    state_text: str,
    *,
    features: Iterable[str] | None = None,
) -> str:
    """Insert structured WebShop memory fields before the raw history section."""

    state_text = _strip_webshop_state_section(state_text)
    history = _history_from_rendered_state(state_text)
    if not history:
        return state_text

    summary = _render_webshop_structured_state(
        history,
        features=tuple(features or ("memory",)),
    )
    pattern = re.compile(r"(\n\n\[History\]\n)", re.DOTALL)
    if pattern.search(state_text):
        return pattern.sub(
            lambda match: f"\n\n[WebShopState]\n{summary}{match.group(1)}",
            state_text,
            count=1,
        )
    return f"{state_text}\n\n[WebShopState]\n{summary}"


def _strip_webshop_state_section(state_text: str) -> str:
    return re.sub(
        r"\n\n\[WebShopState\]\n.*?(?=\n\n\[[A-Za-z0-9_ -]+\]\n|$)",
        "",
        state_text,
        count=1,
        flags=re.DOTALL,
    )


def _strip_candidate_action_section(state_text: str) -> str:
    return re.sub(
        r"\n\n\[CandidateAction\]\n.*?(?=\n\n\[[A-Za-z0-9_ -]+\]\n|$)",
        "",
        state_text,
        count=1,
        flags=re.DOTALL,
    )


def _candidate_conditioned_webshop_state_text(
    state_text: str,
    *,
    macro_action: MacroAction,
    action_text: str,
) -> str:
    state_text = _strip_candidate_action_section(state_text)
    candidate_section = (
        "[CandidateAction]\n"
        f"macro: {macro_action.value}\n"
        f"action: {action_text.strip() or 'none'}"
    )
    pattern = re.compile(r"(\n\n\[History\]\n)", re.DOTALL)
    if pattern.search(state_text):
        return pattern.sub(
            lambda match: f"\n\n{candidate_section}{match.group(1)}",
            state_text,
            count=1,
        )
    return f"{state_text}\n\n{candidate_section}"


def _parse_webshop_state_features(raw: str) -> tuple[str, ...]:
    features = tuple(item.strip() for item in raw.split(",") if item.strip())
    return features or ("memory",)


def _parse_state_features(raw: str) -> tuple[str, ...]:
    features = tuple(item.strip() for item in str(raw or "").split(",") if item.strip())
    return features or ("memory",)


def _parse_webshop_click_ranker_macros(raw: str) -> tuple[str, ...]:
    text = str(raw or "").strip()
    if not text or text.lower() in {"all", "*"}:
        return ()
    macros: list[str] = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        macro = MacroAction(item)
        if not _is_webshop_click_macro(macro):
            raise ValueError(f"WebShop click ranker macro must be a click macro: {item}")
        if macro.value not in macros:
            macros.append(macro.value)
    return tuple(macros)


def _history_from_rendered_state(state_text: str) -> list[dict[str, str]]:
    match = re.search(r"(?:^|\n\n)\[History\]\n(?P<history>.*)$", state_text, flags=re.DOTALL)
    if match is None:
        return []
    history_text = match.group("history").strip()
    if not history_text or history_text == "<empty>":
        return []

    markers = list(re.finditer(r"(?m)^(USER|ASSISTANT):\n", history_text))
    history: list[dict[str, str]] = []
    for index, marker in enumerate(markers):
        content_start = marker.end()
        content_end = markers[index + 1].start() if index + 1 < len(markers) else len(history_text)
        content = history_text[content_start:content_end].strip()
        history.append({"role": marker.group(1).lower(), "content": content})
    return history


def _render_webshop_structured_state(
    history: list[dict[str, str]],
    *,
    features: tuple[str, ...] = ("memory",),
) -> str:
    latest_user = _latest_user_content(history)
    page_type = _webshop_page_type(latest_user)
    action_memory = _webshop_action_memory(history)
    option_groups = _webshop_product_option_groups(latest_user)
    product_candidates = _webshop_result_click_candidates(latest_user)[:10]
    noops = _webshop_noop_click_values(history)
    last_noop = (
        action_memory["last_click_payload"] in noops
        if action_memory["last_click_payload"]
        else False
    )

    clicked_options = list(action_memory["clicked_options_since_product"])
    unique_clicked_options = _dedupe_preserve_order(clicked_options)
    last_option = action_memory["last_option_click"] or "none"
    repeated_last_option = bool(
        action_memory["last_option_click"]
        and clicked_options.count(action_memory["last_option_click"]) > 1
    )

    lines = [
        f"page_type: {page_type}",
        f"buy_available: {_yes_no(_webshop_has_buy_now(latest_user))}",
        f"selected_product: {action_memory['selected_product'] or 'none'}",
        f"last_click_type: {action_memory['last_click_type'] or 'none'}",
        f"last_option_click: {last_option}",
        f"last_option_click_repeated: {_yes_no(repeated_last_option)}",
        f"last_click_left_observation_unchanged: {_yes_no(last_noop)}",
        f"clicked_options_since_product_count: {len(clicked_options)}",
        f"unique_clicked_options_since_product_count: {len(unique_clicked_options)}",
        f"clicked_options_since_product: {_join_limited(clicked_options, limit=12)}",
        f"unique_clicked_options_since_product: {_join_limited(unique_clicked_options, limit=12)}",
        f"available_product_asins: {_join_limited(product_candidates, limit=10)}",
        f"available_option_count: {sum(len(values) for values in option_groups.values())}",
        "available_option_groups:",
    ]
    if option_groups:
        for name, values in option_groups.items():
            lines.append(f"  {name}: {_join_limited(values, limit=12)}")
    else:
        lines.append("  none")
    feature_set = set(features)
    if "candidate_actions" in feature_set:
        lines.extend(_render_webshop_candidate_action_state(latest_user, history))
    if "buy_readiness" in feature_set:
        lines.extend(_render_webshop_buy_readiness_state(latest_user, history))
    if "request_compatibility" in feature_set:
        lines.extend(_render_webshop_request_compatibility_state(latest_user, history))
    if "product_request_compatibility" in feature_set and page_type == "product":
        lines.extend(_render_webshop_request_compatibility_state(latest_user, history))
    return "\n".join(lines)


def _render_webshop_candidate_action_state(
    latest_user: str,
    history: list[dict[str, str]],
) -> list[str]:
    lines = ["candidate_actions:"]
    if _is_webshop_search_page(latest_user):
        lines.append(f"  search: search[{_webshop_search_query(latest_user)}]")
        return lines

    product_candidates = _webshop_result_click_candidates(latest_user)[:10]
    if product_candidates:
        lines.append("  click_product:")
        for candidate in product_candidates:
            title, price = _webshop_result_product_card(latest_user, candidate)
            details = [f"action=click[{candidate}]"]
            if title:
                details.append(f"title={title[:120]}")
            if price:
                details.append(f"price={price}")
            lines.append(f"    - {' | '.join(details)}")

    option_candidates = _webshop_available_option_candidates(latest_user, history)[:20]
    if option_candidates:
        lines.append("  click_option:")
        for candidate in option_candidates:
            group_name = _webshop_option_group_for_value(latest_user, candidate) or "unknown"
            lines.append(f"    - action=click[{candidate}] | group={group_name}")

    navigation_candidates = _webshop_click_candidates_for_macro(
        latest_user,
        MacroAction.CLICK_NAVIGATION,
    )[:10]
    if navigation_candidates:
        lines.append(
            "  click_navigation: "
            + "; ".join(f"click[{candidate}]" for candidate in navigation_candidates)
        )

    info_candidates = _webshop_click_candidates_for_macro(
        latest_user,
        MacroAction.CLICK_INFO,
    )[:10]
    if info_candidates:
        lines.append(
            "  click_info: "
            + "; ".join(f"click[{candidate}]" for candidate in info_candidates)
        )

    if _webshop_has_buy_now(latest_user):
        lines.append("  buy: click[Buy Now]")
    if len(lines) == 1:
        lines.append("  none")
    return lines


def _render_webshop_buy_readiness_state(
    latest_user: str,
    history: list[dict[str, str]],
) -> list[str]:
    option_groups = _webshop_product_option_groups(latest_user)
    selected_groups = _webshop_selected_option_groups(latest_user, history)
    missing_groups = [
        group_name
        for group_name in option_groups
        if group_name not in selected_groups
    ]
    instruction = _webshop_instruction(latest_user)
    price_upper = _webshop_instruction_price_upper(instruction)
    current_price = _webshop_current_product_price(latest_user)
    price_ok = (
        "unknown"
        if price_upper is None or current_price is None
        else _yes_no(current_price <= price_upper)
    )
    buy_available = _webshop_has_buy_now(latest_user)
    buy_ready = buy_available and not missing_groups
    return [
        "buy_readiness:",
        f"  product_page: {_yes_no(_webshop_page_type(latest_user) == 'product')}",
        f"  buy_available: {_yes_no(buy_available)}",
        f"  selected_option_groups: {_join_limited(selected_groups.keys(), limit=12)}",
        f"  missing_option_groups: {_join_limited(missing_groups, limit=12)}",
        f"  all_required_options_selected: {_yes_no(not missing_groups)}",
        f"  instruction_price_upper: {price_upper if price_upper is not None else 'unknown'}",
        f"  current_product_price: {current_price if current_price is not None else 'unknown'}",
        f"  price_constraint_satisfied: {price_ok}",
        f"  buy_ready: {_yes_no(buy_ready)}",
    ]


def _render_webshop_request_compatibility_state(
    latest_user: str,
    history: list[dict[str, str]],
) -> list[str]:
    instruction = _webshop_instruction(latest_user)
    instruction_tokens = _dedupe_preserve_order(_webshop_relevance_tokens(instruction))
    page_type = _webshop_page_type(latest_user)
    visible_content = _webshop_visible_content_without_instruction(latest_user)
    page_tokens = set(_webshop_relevance_tokens(visible_content))
    product_title = _webshop_current_product_title(latest_user)
    title_coverage = _webshop_weighted_token_coverage(
        instruction_tokens,
        _webshop_relevance_tokens(product_title),
    )
    page_coverage = _webshop_weighted_token_coverage(
        instruction_tokens,
        page_tokens,
    )
    missing_terms = [
        token
        for token in instruction_tokens
        if token not in page_tokens
    ]

    price_upper = _webshop_instruction_price_upper(instruction)
    current_price = _webshop_current_product_price(latest_user)
    if price_upper is None or current_price is None:
        price_ok = "unknown"
    else:
        price_ok = _yes_no(current_price <= price_upper)

    option_summaries = _webshop_request_option_summaries(
        latest_user,
        history,
        instruction,
    )
    requested_options = [
        f"{item['group']}={item['target']}"
        for item in option_summaries
        if item["requested"]
    ]
    selected_requested = [
        f"{item['group']}={item['selected']}"
        for item in option_summaries
        if item["requested"] and item["status"] == "matched"
    ]
    missing_groups = [
        str(item["group"])
        for item in option_summaries
        if item["requested"] and item["status"] == "missing"
    ]
    mismatched_groups = [
        f"{item['group']}:{item['selected']}!=~{item['target']}"
        for item in option_summaries
        if item["requested"] and item["status"] == "mismatched"
    ]

    blockers: list[str] = []
    if missing_groups:
        blockers.append("missing_requested_options")
    if mismatched_groups:
        blockers.append("mismatched_requested_options")
    if price_ok == "no":
        blockers.append("price_violation")
    if page_type == "product" and instruction_tokens and title_coverage < 0.15 and page_coverage < 0.35:
        blockers.append("low_product_text_match")
    buy_compatible = "unknown"
    if page_type == "product":
        buy_compatible = _yes_no(not blockers)

    lines = [
        "request_compatibility:",
        f"  instruction_terms: {_join_limited(instruction_tokens, limit=18)}",
        f"  current_product_title: {product_title[:160] if product_title else 'none'}",
        f"  title_term_coverage: {title_coverage:.3f}",
        f"  page_term_coverage: {page_coverage:.3f}",
        f"  missing_instruction_terms_on_page: {_join_limited(missing_terms, limit=18)}",
        f"  instruction_price_upper: {price_upper if price_upper is not None else 'unknown'}",
        f"  current_product_price: {current_price if current_price is not None else 'unknown'}",
        f"  price_ok: {price_ok}",
        f"  requested_option_values: {_join_limited(requested_options, limit=12)}",
        f"  selected_requested_options: {_join_limited(selected_requested, limit=12)}",
        f"  missing_requested_option_groups: {_join_limited(missing_groups, limit=12)}",
        f"  mismatched_requested_option_groups: {_join_limited(mismatched_groups, limit=12)}",
        f"  buy_blockers: {_join_limited(blockers, limit=8)}",
        f"  buy_compatible_with_request: {buy_compatible}",
    ]
    if option_summaries:
        lines.append("  option_request_status:")
        for item in option_summaries[:12]:
            lines.append(
                "    - "
                f"group={item['group']} | "
                f"target={item['target']} | "
                f"selected={item['selected']} | "
                f"status={item['status']} | "
                f"score={item['target_score']:.3f}"
            )
    return lines


def _webshop_request_option_summaries(
    latest_user: str,
    history: list[dict[str, str]],
    instruction: str,
) -> list[dict[str, Any]]:
    option_groups = _webshop_product_option_groups(latest_user)
    if not option_groups:
        return []

    selected_groups = _webshop_selected_option_groups(latest_user, history)
    summaries: list[dict[str, Any]] = []
    for group_name, values in option_groups.items():
        scored: list[tuple[float, int, str, dict[str, Any]]] = []
        for rank, value in enumerate(values):
            score, details = _webshop_option_candidate_score(
                instruction,
                group_name=group_name,
                value=value,
                search_rank=rank,
            )
            scored.append((score, rank, value, details))
        if not scored:
            continue

        scored.sort(key=lambda item: (-item[0], item[1]))
        target_score, _, target_value, target_details = scored[0]
        requested = _webshop_option_value_looks_requested(target_score, target_details)
        selected_value = selected_groups.get(group_name)
        selected_score = 0.0
        selected_details: dict[str, Any] = {}
        if selected_value is not None:
            selected_key = _normalize_webshop_click_value(selected_value)
            for score, _, value, details in scored:
                if _normalize_webshop_click_value(value) == selected_key:
                    selected_score = score
                    selected_details = details
                    break

        if not requested:
            status = "not_requested"
        elif selected_value is None:
            status = "missing"
        elif _webshop_selected_option_matches_request(
            selected_value,
            target_value,
            selected_score=selected_score,
            target_score=target_score,
            selected_details=selected_details,
        ):
            status = "matched"
        else:
            status = "mismatched"

        summaries.append(
            {
                "group": group_name,
                "target": target_value,
                "target_score": float(target_score),
                "selected": selected_value or "none",
                "requested": requested,
                "status": status,
            }
        )
    return summaries


def _webshop_option_value_looks_requested(
    score: float,
    details: dict[str, Any],
) -> bool:
    return bool(
        details.get("exact_match")
        or details.get("subset_match")
        or (details.get("numeric_hit") and details.get("group_hit"))
        or float(details.get("value_overlap", 0.0)) >= 0.6
        or score >= 2.0
    )


def _webshop_selected_option_matches_request(
    selected_value: str,
    target_value: str,
    *,
    selected_score: float,
    target_score: float,
    selected_details: dict[str, Any],
) -> bool:
    if _normalize_webshop_click_value(selected_value) == _normalize_webshop_click_value(target_value):
        return True
    if selected_details.get("exact_match") or selected_details.get("subset_match"):
        return True
    if float(selected_details.get("value_overlap", 0.0)) >= 0.8:
        return True
    return selected_score >= target_score - 0.35 and selected_score >= 1.5


def _webshop_weighted_token_coverage(
    query_tokens: Iterable[str],
    text_tokens: Iterable[str],
) -> float:
    query = list(query_tokens)
    if not query:
        return 0.0
    text_set = set(text_tokens)
    total = sum(_webshop_token_weight(token) for token in query)
    matched = sum(_webshop_token_weight(token) for token in query if token in text_set)
    return matched / max(total, 1.0)


def _webshop_current_product_title(content: str) -> str:
    if _webshop_page_type(content) != "product":
        return ""
    segments = _webshop_segments(content)
    boundary_index = len(segments)
    for index, segment in enumerate(segments):
        lower = segment.lower()
        if (
            lower.startswith(("price:", "rating:"))
            or _webshop_is_info_value(segment)
            or lower == "buy now"
        ):
            boundary_index = index
            break

    for index in range(boundary_index - 1, -1, -1):
        segment = segments[index]
        lower = segment.lower()
        if (
            lower in _WEBSHOP_ATTRIBUTE_LABELS
            or lower in {"back to search", "search", "instruction:", "observation: instruction:"}
            or _webshop_is_navigation_value(segment)
            or _webshop_is_info_value(segment)
            or _ASIN_RE.fullmatch(segment)
            or lower.startswith(("price:", "rating:", "page "))
            or "total results" in lower
        ):
            continue
        return segment
    return ""


def _webshop_visible_content_without_instruction(content: str) -> str:
    segments = _webshop_segments(content)
    visible_segments: list[str] = []
    skip_next = False
    for segment in segments:
        lower = segment.lower()
        if skip_next:
            skip_next = False
            continue
        if "instruction:" in lower:
            skip_next = True
            continue
        if lower in {"webshop", "observation:"}:
            continue
        visible_segments.append(segment)
    return " ".join(visible_segments)


def _webshop_action_memory(history: list[dict[str, str]]) -> dict[str, Any]:
    selected_product = ""
    clicked_options_since_product: list[str] = []
    last_click_type = ""
    last_click_payload = ""
    last_option_click = ""

    for item in history:
        if item.get("role") != "assistant":
            continue
        action = _extract_action_or_none(item.get("content", ""))
        if action is None:
            continue
        lowered = re.sub(r"\s+", " ", action.strip().lower())
        if lowered.startswith("search["):
            selected_product = ""
            clicked_options_since_product = []
            last_click_type = "search"
            last_click_payload = ""
            continue
        if not lowered.startswith("click["):
            continue

        payload = action.strip()[len("click[") :].rstrip("]").strip()
        normalized_payload = _normalize_webshop_click_value(payload)
        click_type = _webshop_refined_action_for_value(_latest_user_content(history), payload)
        last_click_type = click_type.value
        last_click_payload = normalized_payload

        if click_type == MacroAction.CLICK_PRODUCT:
            selected_product = payload.upper()
            clicked_options_since_product = []
            last_option_click = ""
        elif click_type == MacroAction.CLICK_OPTION:
            clicked_options_since_product.append(payload)
            last_option_click = normalized_payload
        elif click_type == MacroAction.CLICK_NAVIGATION and normalized_payload in {
            "back to search",
            "search",
        }:
            selected_product = ""
            clicked_options_since_product = []
            last_option_click = ""

    return {
        "selected_product": selected_product,
        "clicked_options_since_product": clicked_options_since_product,
        "last_click_type": last_click_type,
        "last_click_payload": last_click_payload,
        "last_option_click": last_option_click,
    }


def _webshop_page_type(content: str) -> str:
    if _is_webshop_search_page(content):
        return "search"
    if _is_webshop_results_page(content):
        return "results"
    if _webshop_has_buy_now(content):
        return "product"
    if "your score" in content.lower():
        return "done"
    return "other"


def _webshop_product_option_groups(content: str) -> dict[str, list[str]]:
    segments = _webshop_segments(content)
    boundary_index = len(segments)
    for index, segment in enumerate(segments):
        lower = segment.lower()
        if (
            lower.startswith(("price:", "rating:"))
            or _webshop_is_info_value(segment)
            or lower == "buy now"
        ):
            boundary_index = index
            break

    title_index: int | None = None
    for index in range(boundary_index - 1, -1, -1):
        segment = segments[index]
        lower = segment.lower()
        if (
            lower in _WEBSHOP_ATTRIBUTE_LABELS
            or lower in {"back to search", "search", "instruction:", "observation: instruction:"}
            or _webshop_is_navigation_value(segment)
            or _webshop_is_info_value(segment)
            or _ASIN_RE.fullmatch(segment)
            or lower.startswith(("price:", "rating:", "page "))
            or "total results" in lower
        ):
            continue
        title_index = index
        break

    groups: dict[str, list[str]] = {}
    current_label: str | None = None
    for index, segment in enumerate(segments[:boundary_index]):
        lower = segment.lower()
        if lower in _WEBSHOP_ATTRIBUTE_LABELS:
            current_label = lower
            groups.setdefault(current_label, [])
            continue
        if index == title_index:
            current_label = None
            continue
        if current_label is None:
            continue
        if _webshop_fine_product_page_click_candidate(segment):
            groups[current_label].append(segment)
    return {key: values for key, values in groups.items() if values}


def _webshop_available_option_candidates(
    content: str,
    history: list[dict[str, str]],
    *,
    suppress_values: set[str] | None = None,
) -> list[str]:
    option_groups = _webshop_product_option_groups(content)
    if not option_groups:
        return _webshop_click_candidates_for_macro(
            content,
            MacroAction.CLICK_OPTION,
            suppress_values=suppress_values,
        )

    selected_groups = _webshop_selected_option_groups(content, history)
    suppress_values = suppress_values or set()
    candidates: list[str] = []
    seen: set[str] = set()
    for group_name, values in option_groups.items():
        if group_name in selected_groups:
            continue
        for value in values:
            key = _normalize_webshop_click_value(value)
            if not key or key in seen or key in suppress_values:
                continue
            seen.add(key)
            candidates.append(value)
    return candidates


def _webshop_selected_option_groups(
    content: str,
    history: list[dict[str, str]],
) -> dict[str, str]:
    option_groups = _webshop_product_option_groups(content)
    if not option_groups:
        return {}
    value_to_group: dict[str, str] = {}
    for group_name, values in option_groups.items():
        for value in values:
            value_to_group[_normalize_webshop_click_value(value)] = group_name

    selected: dict[str, str] = {}
    action_memory = _webshop_action_memory(history)
    for clicked_value in action_memory["clicked_options_since_product"]:
        key = _normalize_webshop_click_value(clicked_value)
        group_name = value_to_group.get(key)
        if group_name is not None:
            selected[group_name] = clicked_value
    return selected


def _webshop_option_group_for_value(content: str, value: str) -> str:
    key = _normalize_webshop_click_value(value)
    for group_name, values in _webshop_product_option_groups(content).items():
        for candidate in values:
            if _normalize_webshop_click_value(candidate) == key:
                return group_name
    return ""


def _dedupe_preserve_order(items: Iterable[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for item in items:
        key = _normalize_webshop_click_value(item)
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def _join_limited(items: Iterable[str], *, limit: int) -> str:
    values = [str(item) for item in items if str(item)]
    if not values:
        return "none"
    rendered = values[:limit]
    suffix = f"; +{len(values) - limit} more" if len(values) > limit else ""
    return "; ".join(rendered) + suffix


def _yes_no(value: bool) -> str:
    return "true" if value else "false"


def _webshop_current_task_boundary(history: list[dict[str, str]]) -> int | None:
    for index in range(len(history) - 1, -1, -1):
        item = history[index]
        if item.get("role") != "user":
            continue
        content = item.get("content", "").lstrip()
        if content.startswith("WebShop [SEP] Instruction:"):
            return index
    return None


def _structured_command_selection_prompt(
    benchmark_name: str,
    macro_action: MacroAction,
    history: list[dict[str, str]],
    candidates: list[str],
) -> str:
    latest_user = _latest_user_content(history)
    task_goal = _dmpo_task_goal_from_history(benchmark_name, history)
    recent_actions = [
        action
        for item in history
        if item.get("role") == "assistant"
        for action in [_extract_action_or_none(item.get("content", ""))]
        if action
    ][-6:]
    candidate_lines = "\n".join(
        f"{index}. {candidate}"
        for index, candidate in enumerate(candidates, start=1)
    )
    recent_text = "\n".join(f"- {action}" for action in recent_actions) or "none"
    return (
        f"Benchmark: {_display_benchmark(benchmark_name)}\n"
        f"Selected macro action: {macro_action.value}\n\n"
        f"Task goal:\n{task_goal or 'unknown'}\n\n"
        f"Latest observation/task:\n{latest_user}\n\n"
        f"Recent actions:\n{recent_text}\n\n"
        f"Candidate commands:\n{candidate_lines}"
    )


def _phase_aligned_structured_commands(
    benchmark_name: str,
    macro_action: MacroAction,
    history: list[dict[str, str]],
    *,
    limit: int,
) -> tuple[str, ...]:
    """Keep executor commands whose inferred phase matches the critic decision."""

    candidates = structured_dmpo_command_candidates(
        benchmark_name,
        macro_action,
        history,
        limit=64,
    )
    aligned: list[str] = []
    for command in candidates:
        try:
            inferred = infer_dmpo_macro_action(
                benchmark_name,
                command,
                history=history,
            )
        except ValueError:
            continue
        if inferred == macro_action:
            aligned.append(command)
        if len(aligned) >= max(1, int(limit)):
            break
    return tuple(aligned)


def _rank_environment_commands(
    history: list[dict[str, str]],
    commands: Iterable[str],
    *,
    limit: int,
) -> tuple[str, ...]:
    """Rank public commands using only the task, observation, and recent actions."""

    candidates = tuple(commands)
    task = _dmpo_task_goal_from_history("scienceworld", history)
    latest = _latest_user_content(history)
    recent = {
        _normalize_command_text(action)
        for item in history[-12:]
        if item.get("role") == "assistant"
        for action in [_extract_action_or_none(item.get("content", ""))]
        if action
    }
    stopwords = {
        "a", "an", "and", "in", "into", "of", "on", "or", "the", "to", "with",
        "activate", "close", "connect", "deactivate", "disconnect", "examine", "focus",
        "look", "mix", "move", "pick", "pour", "put", "read", "take", "teleport", "use",
    }

    def tokens(text: str) -> set[str]:
        return {
            token
            for token in re.findall(r"[a-z0-9]+", text.lower())
            if token not in stopwords and len(token) > 1
        }

    task_tokens = tokens(task)
    observation_tokens = tokens(latest)
    generic = {"agent", "air", "inventory", "object"}

    def score(indexed: tuple[int, str]) -> tuple[int, int]:
        index, command = indexed
        command_tokens = tokens(command)
        value = 3 * len(command_tokens & task_tokens)
        value += 2 * len(command_tokens & observation_tokens)
        value -= len(command_tokens & generic)
        if _normalize_command_text(command) in recent:
            value -= 6
        return value, -index

    ranked = sorted(enumerate(candidates), key=score, reverse=True)
    return tuple(command for _, command in ranked[: max(1, limit)])


def _dmpo_task_goal_from_history(
    benchmark_name: str,
    history: list[dict[str, str]],
) -> str:
    benchmark = _config_name(benchmark_name)
    goal = ""
    for item in history:
        if item.get("role") != "user":
            continue
        content = item.get("content", "")
        if benchmark in {"scienceworld", "sciworld"}:
            match = re.search(r"Your task is to (?P<goal>.*?)(?:\n|$)", content, flags=re.DOTALL)
        elif benchmark == "alfworld":
            match = re.search(r"Your task is to:\s*(?P<goal>.*?)(?:\n|$)", content, flags=re.DOTALL)
        else:
            match = None
        if match is not None:
            goal = re.sub(r"\s+", " ", match.group("goal")).strip().rstrip(".")
    return goal


def _parse_structured_command_choice(raw_choice: str, candidates: list[str]) -> str | None:
    text = raw_choice.strip()
    action = _extract_action_or_none(text) if "Action:" in text else None
    if action:
        text = action
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    first_line = first_line.strip("\"'`").strip()
    if first_line.isdigit():
        index = int(first_line) - 1
        if 0 <= index < len(candidates):
            return candidates[index]

    normalized_choice = _normalize_command_text(first_line)
    for candidate in candidates:
        if _normalize_command_text(candidate) == normalized_choice:
            return candidate
    normalized_full = _normalize_command_text(text)
    for candidate in candidates:
        normalized_candidate = _normalize_command_text(candidate)
        if normalized_candidate and normalized_candidate in normalized_full:
            return candidate
    return None


def _normalize_command_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower()).strip(" .")


def _command_rule(benchmark_name: str, action: MacroAction) -> str:
    benchmark = _config_name(benchmark_name)
    if benchmark == "webshop":
        if action == MacroAction.SEARCH:
            return "use search[keywords]"
        if action == MacroAction.CLICK:
            return (
                "use click[value], where value is an available page option except Buy Now; "
                "copy value exactly from the current observation; never output click[Buy Now] "
                "for this macro"
            )
        if action == MacroAction.CLICK_PRODUCT:
            return "use click[value], where value is an available product id such as B012345678"
        if action == MacroAction.CLICK_OPTION:
            return "use click[value], where value is an available product option such as size, color, pack count, or style"
        if action == MacroAction.CLICK_NAVIGATION:
            return "use click[value], where value is a navigation option such as Next >, < Prev, or Back to Search"
        if action == MacroAction.CLICK_INFO:
            return "use click[value], where value is an information tab such as Description, Features, or Reviews"
        if action == MacroAction.BUY:
            return "use click[Buy Now] exactly"
    if benchmark == "scienceworld":
        return {
            MacroAction.SW_EXPLORE: "choose an executable navigation or room-inspection command",
            MacroAction.SW_TARGET: "choose an executable focus, look, examine, or read command for the task target",
            MacroAction.SW_COLLECT: "choose an executable pick up or take command for the target or needed tool",
            MacroAction.SW_OPERATE: "choose an executable use, connect, activate, pour, mix, select, or wait command",
            MacroAction.SW_PLACE: "choose an executable put, move, or drop command for the target",
            MacroAction.SELECT: "use a numeric option such as 0",
            MacroAction.TELEPORT: "begin with teleport to",
            MacroAction.TELEPORT_GOAL: "begin with teleport to the goal room",
            MacroAction.TELEPORT_EXPLORE: "begin with teleport to a non-current room",
            MacroAction.FOCUS: "begin with focus on",
            MacroAction.FOCUS_TARGET: "begin with focus on",
            MacroAction.PICK_UP: "begin with pick up",
            MacroAction.PICK_UP_TARGET: "begin with pick up",
            MacroAction.PICK_UP_TOOL: "begin with pick up",
            MacroAction.LOOK: "use look around",
            MacroAction.LOOK_AROUND: "use look around",
            MacroAction.LOOK_AT: "begin with look at",
            MacroAction.LOOK_AT_TARGET: "begin with look at",
            MacroAction.EXAMINE_TARGET: "begin with examine",
            MacroAction.READ_TARGET: "begin with read",
            MacroAction.PLACE_TARGET: "begin with put",
            MacroAction.USE_TOOL_ON_TARGET: "begin with use",
        }.get(action, f"begin with {action.value.replace('_', ' ')}")
    if benchmark == "alfworld":
        return {
            MacroAction.AW_SEARCH: "choose an executable go to, open, look, examine, inventory, or think command to locate the target",
            MacroAction.AW_RETRIEVE: "choose an executable go to, open, or take command to retrieve the target object",
            MacroAction.AW_TRANSFORM: "choose an executable go to, clean, heat, cool, toggle, or use command for the target",
            MacroAction.AW_PLACE: "choose an executable go to or put command for the final destination",
            MacroAction.AW_RECOVER: "choose an executable look, inventory, examine, think, or search command to recover state",
            MacroAction.GO_TO: "begin with go to",
            MacroAction.GO_TO_SEARCH: "begin with go to",
            MacroAction.GO_TO_OBJECT: "begin with go to",
            MacroAction.GO_TO_TARGET: "begin with go to",
            MacroAction.OPEN_CURRENT: "begin with open",
            MacroAction.TAKE_TARGET: "begin with take",
            MacroAction.PUT_TARGET: "begin with put",
            MacroAction.CLEAN_TARGET: "begin with clean",
            MacroAction.HEAT_TARGET: "begin with heat",
            MacroAction.COOL_TARGET: "begin with cool",
            MacroAction.LOOK: "begin with look or look at",
            MacroAction.THINK: "begin with think or brainstorm",
            MacroAction.TOGGLE: "begin with toggle, turn on, or turn off",
            MacroAction.TOGGLE_TARGET: "begin with toggle, turn on, or turn off",
        }.get(action, f"begin with {action.value.replace('_', ' ')}")
    return f"use action type {action.value}"


def _fallback_response(
    benchmark_name: str,
    action: MacroAction,
    history: list[dict[str, str]] | None = None,
) -> str:
    benchmark = _config_name(benchmark_name)
    command = "look around"
    if benchmark == "webshop":
        command = _webshop_fallback_command(action, history or [])
    elif benchmark == "scienceworld":
        candidates = structured_dmpo_command_candidates(benchmark_name, action, history or [], limit=1)
        command = candidates[0] if candidates else {
            MacroAction.SELECT: "0",
            MacroAction.TELEPORT: "teleport to kitchen",
            MacroAction.FOCUS: "focus on object",
            MacroAction.PICK_UP: "pick up object",
            MacroAction.LOOK_AT: "look at object",
            MacroAction.WAIT: "wait1",
            MacroAction.SW_EXPLORE: "look around",
            MacroAction.SW_TARGET: "focus on object",
            MacroAction.SW_COLLECT: "pick up object",
            MacroAction.SW_OPERATE: "wait1",
            MacroAction.SW_PLACE: "put object in box",
        }.get(action, f"{action.value.replace('_', ' ')} object")
        if action == MacroAction.LOOK:
            command = "look around"
    elif benchmark == "alfworld":
        candidates = structured_dmpo_command_candidates(benchmark_name, action, history or [], limit=1)
        command = candidates[0] if candidates else {
            MacroAction.GO_TO: "go to countertop 1",
            MacroAction.TAKE: "take object 1 from countertop 1",
            MacroAction.PUT: "put object 1 in/on countertop 1",
            MacroAction.LOOK: "look",
            MacroAction.THINK: "think of a new approach",
            MacroAction.TOGGLE: "toggle object 1",
            MacroAction.AW_SEARCH: "look",
            MacroAction.AW_RETRIEVE: "take object 1 from countertop 1",
            MacroAction.AW_TRANSFORM: "look",
            MacroAction.AW_PLACE: "put object 1 in/on countertop 1",
            MacroAction.AW_RECOVER: "look",
        }.get(action, f"{action.value.replace('_', ' ')} object 1")
    return f"Thought: I will take the selected type of action.\nAction: {command}"


_ASIN_RE = re.compile(r"^B[0-9A-Z]{9}$", re.IGNORECASE)
_PRICE_RE = re.compile(r"^\$?\d+(?:\.\d+)?$")
_WEBSHOP_ATTRIBUTE_LABELS = {
    "age range",
    "brand",
    "capacity",
    "color",
    "count",
    "flavor",
    "item package quantity",
    "material",
    "number of items",
    "package quantity",
    "pattern",
    "scent",
    "shape",
    "size",
    "style",
}
_WEBSHOP_LOW_PRIORITY_CLICKABLES = ("Description", "Features", "Reviews", "< Prev", "Next >")
_WEBSHOP_RELEVANCE_STOPWORDS = {
    "a",
    "about",
    "am",
    "an",
    "and",
    "are",
    "be",
    "below",
    "buy",
    "can",
    "dollar",
    "dollars",
    "for",
    "from",
    "get",
    "give",
    "has",
    "have",
    "i",
    "im",
    "in",
    "is",
    "it",
    "its",
    "like",
    "looking",
    "lower",
    "me",
    "need",
    "needs",
    "of",
    "or",
    "pick",
    "price",
    "priced",
    "product",
    "than",
    "that",
    "the",
    "to",
    "under",
    "want",
    "with",
    "would",
}
_WEBSHOP_TOKEN_ALIASES = {
    "lbs": "pound",
    "lb": "pound",
    "pounds": "pound",
    "ounces": "ounce",
    "oz": "ounce",
    "inches": "inch",
    "in": "inch",
    "ft": "foot",
    "feet": "foot",
    "mm": "millimeter",
    "millimeters": "millimeter",
    "millimetres": "millimeter",
    "pcs": "piece",
    "pc": "piece",
    "pieces": "piece",
    "colour": "color",
}
_WEBSHOP_NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
}


def _webshop_fallback_command(action: MacroAction, history: list[dict[str, str]]) -> str:
    latest_user = _latest_user_content(history)
    if action == MacroAction.SEARCH:
        return f"search[{_webshop_search_query(latest_user)}]"
    if action == MacroAction.BUY:
        return "click[Buy Now]" if _webshop_has_buy_now(latest_user) else _webshop_click_command(latest_user)
    if _is_webshop_click_macro(action):
        for candidate in _webshop_click_candidates_for_macro(latest_user, action):
            return f"click[{candidate}]"
        return _webshop_click_command(latest_user)
    return _webshop_click_command(latest_user)


def _is_webshop_env_action_available(action_text: str, history: list[dict[str, str]]) -> bool:
    latest_user = _latest_user_content(history)
    action = action_text.strip()
    lowered = re.sub(r"\s+", " ", action.lower())
    if lowered.startswith("search["):
        return True
    if not lowered.startswith("click["):
        return False
    payload = _normalize_webshop_click_value(lowered.removeprefix("click[").rstrip("]"))
    if payload == "buy now":
        return _webshop_has_buy_now(latest_user)
    return any(
        _normalize_webshop_click_value(segment) == payload
        for segment in _webshop_segments(latest_user)
    )


def _webshop_last_action_was_product_option_click(history: Iterable[dict[str, str]]) -> bool:
    for item in reversed(list(history)):
        if item.get("role") != "assistant":
            continue
        action = _extract_action_or_none(item.get("content", ""))
        if action is None:
            continue
        return _is_webshop_product_option_click(action)
    return False


def _is_webshop_product_option_click(action_text: str) -> bool:
    lowered = re.sub(r"\s+", " ", action_text.strip().lower())
    if not lowered.startswith("click["):
        return False
    payload = lowered.removeprefix("click[").rstrip("]").strip()
    if not payload or payload in {
        "< prev",
        "back to search",
        "buy",
        "buy now",
        "description",
        "features",
        "next >",
        "purchase",
        "reviews",
    }:
        return False
    return _ASIN_RE.fullmatch(payload) is None


def _webshop_click_command(content: str) -> str:
    if _is_webshop_search_page(content):
        return f"search[{_webshop_search_query(content)}]"

    for candidate in _webshop_click_candidates(content):
        return f"click[{candidate}]"

    return f"search[{_webshop_search_query(content)}]"


def _webshop_click_candidates(
    content: str,
    *,
    limit: int = 30,
    suppress_values: set[str] | None = None,
) -> list[str]:
    if _is_webshop_search_page(content):
        return []
    if _is_webshop_results_page(content):
        candidates = _webshop_result_click_candidates(content)
    else:
        candidates = _webshop_non_buy_click_candidates(content)

    suppress_values = suppress_values or set()
    deduped: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = _normalize_webshop_click_value(candidate)
        if not key or key in seen or key in suppress_values:
            continue
        seen.add(key)
        deduped.append(candidate)
        if len(deduped) >= limit:
            break
    return deduped


def _webshop_click_candidates_for_macro(
    content: str,
    macro_action: MacroAction,
    *,
    limit: int = 30,
    suppress_values: set[str] | None = None,
) -> list[str]:
    if macro_action == MacroAction.CLICK:
        return _webshop_click_candidates(
            content,
            limit=limit,
            suppress_values=suppress_values,
        )

    suppress_values = suppress_values or set()
    candidates: list[str] = []
    for candidate in _webshop_all_click_candidates(content):
        if _webshop_refined_action_for_value(content, candidate) != macro_action:
            continue
        key = _normalize_webshop_click_value(candidate)
        if key in suppress_values:
            continue
        candidates.append(candidate)
        if len(candidates) >= limit:
            break
    return candidates


def _webshop_all_click_candidates(content: str) -> list[str]:
    if _is_webshop_search_page(content):
        return []
    if _is_webshop_results_page(content):
        segments = _webshop_segments(content)
        candidates = [
            segment
            for segment in segments
            if _ASIN_RE.fullmatch(segment) or _webshop_is_navigation_value(segment)
        ]
    else:
        segments = _webshop_segments(content)
        candidates = [
            *_webshop_product_option_candidates(content),
            *(
                segment
                for segment in segments
                if _webshop_is_navigation_value(segment)
                or _webshop_is_info_value(segment)
            ),
        ]

    deduped: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = _normalize_webshop_click_value(candidate)
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(candidate)
    return deduped


def _is_webshop_click_macro(action: MacroAction) -> bool:
    return action in {
        MacroAction.CLICK,
        MacroAction.CLICK_PRODUCT,
        MacroAction.CLICK_OPTION,
        MacroAction.CLICK_NAVIGATION,
        MacroAction.CLICK_INFO,
    }


def _webshop_refined_action_for_command(
    action_text: str,
    history: list[dict[str, str]],
) -> MacroAction:
    lowered = re.sub(r"\s+", " ", action_text.strip().lower())
    if lowered.startswith("search["):
        return MacroAction.SEARCH
    if not lowered.startswith("click["):
        raise ValueError(f"Not a WebShop click command: {action_text!r}")
    payload = action_text.strip()[len("click[") :].rstrip("]").strip()
    latest_user = _latest_user_content(history)
    return _webshop_refined_action_for_value(latest_user, payload)


def _webshop_refined_action_for_value(content: str, value: str) -> MacroAction:
    normalized = _normalize_webshop_click_value(value)
    if normalized in {"buy", "buy now", "purchase"}:
        return MacroAction.BUY
    if _ASIN_RE.fullmatch(value.strip()):
        return MacroAction.CLICK_PRODUCT
    if _webshop_is_navigation_value(value):
        return MacroAction.CLICK_NAVIGATION
    if _webshop_is_info_value(value):
        return MacroAction.CLICK_INFO
    return MacroAction.CLICK_OPTION


def _webshop_is_navigation_value(value: str) -> bool:
    return _normalize_webshop_click_value(value) in {
        "< prev",
        "next >",
        "back to search",
    }


def _webshop_is_info_value(value: str) -> bool:
    return _normalize_webshop_click_value(value) in {
        "description",
        "features",
        "reviews",
    }


def _webshop_product_option_candidates(content: str) -> list[str]:
    segments = _webshop_segments(content)
    boundary_index = len(segments)
    for index, segment in enumerate(segments):
        lower = segment.lower()
        if (
            lower.startswith(("price:", "rating:"))
            or _webshop_is_info_value(segment)
            or lower == "buy now"
        ):
            boundary_index = index
            break

    title_index: int | None = None
    for index in range(boundary_index - 1, -1, -1):
        segment = segments[index]
        lower = segment.lower()
        if (
            lower in _WEBSHOP_ATTRIBUTE_LABELS
            or lower in {"back to search", "search", "instruction:", "observation: instruction:"}
            or _webshop_is_navigation_value(segment)
            or _webshop_is_info_value(segment)
            or _ASIN_RE.fullmatch(segment)
            or lower.startswith(("price:", "rating:", "page "))
            or "total results" in lower
        ):
            continue
        title_index = index
        break

    candidates: list[str] = []
    in_attribute_block = False
    for index, segment in enumerate(segments[:boundary_index]):
        lower = segment.lower()
        if lower in _WEBSHOP_ATTRIBUTE_LABELS:
            in_attribute_block = True
            continue
        if index == title_index:
            in_attribute_block = False
            continue
        if not in_attribute_block:
            continue
        if _webshop_fine_product_page_click_candidate(segment):
            candidates.append(segment)
    return candidates


def _webshop_fine_product_page_click_candidate(segment: str) -> bool:
    lower = segment.lower()
    if not segment or lower == "buy now":
        return False
    if lower in {"back to search", "search", "instruction:", "observation: instruction:"}:
        return False
    if lower in _WEBSHOP_ATTRIBUTE_LABELS:
        return False
    if _ASIN_RE.fullmatch(segment):
        return False
    if lower.startswith(("price:", "rating:", "page ")):
        return False
    if "total results" in lower or lower.startswith(("observation:", "webshop")):
        return False
    return len(segment) <= 90


def _webshop_click_selection_prompt(
    content: str,
    candidates: list[str],
    *,
    show_product_cards: bool = False,
) -> str:
    instruction = _webshop_instruction(content)
    candidate_lines = "\n".join(
        f"{index}. "
        f"{_webshop_click_candidate_label(content, candidate, show_product_cards=show_product_cards)}"
        for index, candidate in enumerate(candidates)
    )
    return (
        "Task instruction:\n"
        f"{instruction or '<unknown>'}\n\n"
        "Current observation:\n"
        f"{content}\n\n"
        f"{_webshop_click_candidates_heading(show_product_cards)}"
        f"{candidate_lines}\n\n"
        "Choose the single candidate that best advances the task. "
        "Return only the candidate value or its number."
    )


def _webshop_click_candidates_heading(show_product_cards: bool) -> str:
    if show_product_cards:
        return "Clickable candidates. Each line starts with the exact click value:\n"
    return "Clickable candidates:\n"


def _webshop_click_candidate_label(
    content: str,
    candidate: str,
    *,
    show_product_cards: bool,
) -> str:
    if show_product_cards and _ASIN_RE.fullmatch(candidate):
        title, price = _webshop_result_product_card(content, candidate)
        details = [item for item in (title, price) if item]
        if details:
            return " | ".join([candidate, *details])
    return candidate


def _webshop_result_product_card(content: str, asin: str) -> tuple[str, str]:
    segments = _webshop_segments(content)
    for index, segment in enumerate(segments):
        if segment.upper() != asin.upper():
            continue

        title = ""
        price = ""
        for value in segments[index + 1 : index + 7]:
            lower = value.lower()
            if _ASIN_RE.fullmatch(value) or value in {"Next >", "< Prev"}:
                break
            if lower.startswith("page ") or "total results" in lower:
                break
            if _PRICE_RE.fullmatch(value):
                price = value
                break
            if not title and not lower.startswith(("price:", "rating:")):
                title = value[:180]
        return title, price
    return "", ""


def _webshop_current_product_price(content: str) -> float | None:
    segments = _webshop_segments(content)
    for segment in segments:
        lower = segment.lower()
        if lower.startswith("price:"):
            parsed = _webshop_parse_price(segment)
            if parsed is not None:
                return parsed
    for segment in segments:
        parsed = _webshop_parse_price(segment)
        if parsed is not None and "$" in segment:
            return parsed
    return None


def _rank_webshop_product_candidates_structured(
    content: str,
    candidates: list[str],
    product_catalog: dict[str, Any],
    product_prices: dict[str, float],
    *,
    scorer: str = "structured",
    weights: dict[str, float] | None = None,
) -> tuple[str, dict[str, Any]]:
    instruction = _webshop_instruction(content)
    price_upper = _webshop_instruction_price_upper(instruction)
    scored: list[tuple[float, int, str, dict[str, Any]]] = []
    for rank, candidate in enumerate(candidates):
        asin = candidate.upper()
        title, card_price_text = _webshop_result_product_card(content, candidate)
        product = product_catalog.get(asin, {})
        product_price = product_prices.get(asin)
        if product_price is None:
            product_price = _webshop_parse_price(card_price_text)
        if scorer == "linear":
            score, details = _webshop_product_candidate_score_linear(
                instruction,
                title=title,
                product=product,
                price=product_price,
                price_upper=price_upper,
                search_rank=rank,
                weights=weights or {},
            )
        else:
            score, details = _webshop_product_candidate_score(
                instruction,
                title=title,
                product=product,
                price=product_price,
                price_upper=price_upper,
                search_rank=rank,
            )
        scored.append((score, rank, candidate, details))

    if not scored:
        return candidates[0], {"product_scorer_issue": "no_candidates"}

    scored.sort(key=lambda item: (-item[0], item[1]))
    top = scored[: min(10, len(scored))]
    selected = top[0][2]
    return selected, {
        "product_scorer": scorer,
        "product_scorer_selected_index": top[0][1],
        "product_scorer_price_upper": price_upper,
        "product_scorer_scores": {
            candidate: {
                "score": float(score),
                **details,
            }
            for score, _, candidate, details in top
        },
    }


def _load_webshop_product_scorer_weights(path: str | None) -> dict[str, float] | None:
    if path is None:
        return None
    weights_path = Path(path).expanduser()
    with weights_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    raw_weights = payload.get("weights", payload)
    if not isinstance(raw_weights, dict):
        raise ValueError(f"Invalid WebShop product scorer weights: {weights_path}")
    return {str(name): float(value) for name, value in raw_weights.items()}


def _rank_webshop_option_candidates_structured(
    content: str,
    candidates: list[str],
    history: list[dict[str, str]],
) -> tuple[str, dict[str, Any]]:
    instruction = _webshop_instruction(content)
    selected_groups = _webshop_selected_option_groups(content, history)
    scored: list[tuple[float, int, str, dict[str, Any]]] = []
    for rank, candidate in enumerate(candidates):
        group_name = _webshop_option_group_for_value(content, candidate)
        score, details = _webshop_option_candidate_score(
            instruction,
            group_name=group_name,
            value=candidate,
            search_rank=rank,
        )
        scored.append((score, rank, candidate, details))

    if not scored:
        return candidates[0], {"option_scorer_issue": "no_candidates"}

    scored.sort(key=lambda item: (-item[0], item[1]))
    top = scored[: min(10, len(scored))]
    selected = top[0][2]
    return selected, {
        "option_scorer": "structured",
        "option_scorer_selected_index": top[0][1],
        "selected_option_groups": selected_groups,
        "option_scorer_scores": {
            candidate: {
                "score": float(score),
                **details,
            }
            for score, _, candidate, details in top
        },
    }


def _webshop_option_candidate_score(
    instruction: str,
    *,
    group_name: str,
    value: str,
    search_rank: int,
) -> tuple[float, dict[str, Any]]:
    instruction_tokens = _webshop_relevance_tokens(instruction)
    instruction_set = set(instruction_tokens)
    value_tokens = _webshop_relevance_tokens(value)
    group_tokens = _webshop_relevance_tokens(group_name)
    if not value_tokens:
        return -0.02 * search_rank, {
            "group": group_name,
            "value_overlap": 0.0,
            "instruction_coverage": 0.0,
            "exact_match": False,
            "group_hit": False,
            "rank": search_rank,
        }

    value_weight_total = sum(_webshop_token_weight(token) for token in value_tokens)
    instruction_weight_total = sum(_webshop_token_weight(token) for token in instruction_tokens)
    matched_value_weight = sum(
        _webshop_token_weight(token) for token in value_tokens if token in instruction_set
    )
    value_overlap = matched_value_weight / max(value_weight_total, 1.0)
    instruction_coverage = matched_value_weight / max(instruction_weight_total, 1.0)

    normalized_instruction = _webshop_normalized_text(instruction)
    normalized_value = _webshop_normalized_text(value)
    exact_match = bool(normalized_value and normalized_value in normalized_instruction)
    subset_match = bool(value_tokens and set(value_tokens) <= instruction_set)
    group_hit = any(token in instruction_set for token in group_tokens)
    numeric_hit = any(
        token in instruction_set
        for token in value_tokens
        if token.isdigit() or re.fullmatch(r"\d+(?:\.\d+)?", token)
    )
    rank_score = -0.02 * search_rank
    score = (
        4.0 * float(exact_match)
        + 2.5 * float(subset_match)
        + 3.0 * value_overlap
        + 1.25 * instruction_coverage
        + 0.5 * float(group_hit)
        + 0.4 * float(numeric_hit)
        + rank_score
    )
    if value_overlap == 0.0 and not exact_match:
        score -= 0.5
    return score, {
        "group": group_name,
        "rank": search_rank,
        "value_overlap": round(value_overlap, 4),
        "instruction_coverage": round(instruction_coverage, 4),
        "exact_match": exact_match,
        "subset_match": subset_match,
        "group_hit": group_hit,
        "numeric_hit": numeric_hit,
    }


def _webshop_product_candidate_score(
    instruction: str,
    *,
    title: str,
    product: Any,
    price: float | None,
    price_upper: float | None,
    search_rank: int,
) -> tuple[float, dict[str, Any]]:
    instruction_tokens = _webshop_relevance_tokens(instruction)
    instruction_set = set(instruction_tokens)
    if not instruction_tokens:
        return -0.02 * search_rank, {"title": title[:120], "rank": search_rank}

    product_dict = product if isinstance(product, dict) else {}
    title_text = title or str(product_dict.get("Title") or product_dict.get("name") or "")
    title_tokens = set(_webshop_relevance_tokens(title_text))
    metadata_text = " ".join(_webshop_product_metadata_fields(product_dict))
    metadata_tokens = set(_webshop_relevance_tokens(metadata_text))
    all_tokens = title_tokens | metadata_tokens

    token_weight_total = sum(_webshop_token_weight(token) for token in instruction_tokens)
    title_overlap = sum(
        _webshop_token_weight(token) for token in instruction_tokens if token in title_tokens
    ) / max(token_weight_total, 1.0)
    metadata_overlap = sum(
        _webshop_token_weight(token) for token in instruction_tokens if token in all_tokens
    ) / max(token_weight_total, 1.0)

    attribute_hits = _webshop_attribute_hits(instruction, instruction_set, product_dict)
    option_hits = _webshop_option_hits(instruction, instruction_set, product_dict)
    query_overlap = _webshop_query_overlap(instruction_set, product_dict)
    price_score = _webshop_price_score(price, price_upper)
    rank_score = -0.025 * search_rank

    score = (
        4.0 * title_overlap
        + 2.0 * metadata_overlap
        + 0.65 * min(attribute_hits, 4)
        + 0.85 * min(option_hits, 3)
        + 0.75 * query_overlap
        + price_score
        + rank_score
    )
    return score, {
        "title": title_text[:160],
        "rank": search_rank,
        "price": price,
        "title_overlap": round(title_overlap, 4),
        "metadata_overlap": round(metadata_overlap, 4),
        "attribute_hits": attribute_hits,
        "option_hits": option_hits,
        "query_overlap": round(query_overlap, 4),
        "price_score": round(price_score, 4),
    }


def _webshop_product_candidate_score_linear(
    instruction: str,
    *,
    title: str,
    product: Any,
    price: float | None,
    price_upper: float | None,
    search_rank: int,
    weights: dict[str, float],
) -> tuple[float, dict[str, Any]]:
    features, details = _webshop_product_candidate_features(
        instruction,
        title=title,
        product=product,
        price=price,
        price_upper=price_upper,
        search_rank=search_rank,
    )
    score = sum(float(weights.get(name, 0.0)) * value for name, value in features.items())
    return score, {
        **details,
        "linear_features": {name: round(value, 4) for name, value in features.items()},
    }


def _webshop_product_candidate_features(
    instruction: str,
    *,
    title: str,
    product: Any,
    price: float | None,
    price_upper: float | None,
    search_rank: int,
) -> tuple[dict[str, float], dict[str, Any]]:
    instruction_tokens = _webshop_relevance_tokens(instruction)
    instruction_set = set(instruction_tokens)
    product_dict = product if isinstance(product, dict) else {}
    title_text = title or str(product_dict.get("Title") or product_dict.get("name") or "")
    title_tokens_list = _webshop_relevance_tokens(title_text)
    title_tokens = set(title_tokens_list)
    metadata_text = " ".join(_webshop_product_metadata_fields(product_dict))
    metadata_tokens_list = _webshop_relevance_tokens(metadata_text)
    metadata_tokens = set(metadata_tokens_list)
    all_tokens = title_tokens | metadata_tokens

    instruction_weight_total = sum(_webshop_token_weight(token) for token in instruction_tokens)
    title_weight_total = sum(_webshop_token_weight(token) for token in title_tokens_list)
    metadata_weight_total = sum(_webshop_token_weight(token) for token in metadata_tokens_list)

    matched_title_weight = sum(
        _webshop_token_weight(token) for token in instruction_tokens if token in title_tokens
    )
    matched_metadata_weight = sum(
        _webshop_token_weight(token) for token in instruction_tokens if token in all_tokens
    )

    specific_instruction_tokens = [
        token
        for token in instruction_tokens
        if token.isdigit() or re.fullmatch(r"\d+(?:\.\d+)?", token) or len(token) >= 5
    ]
    specific_weight_total = sum(_webshop_token_weight(token) for token in specific_instruction_tokens)
    specific_title_weight = sum(
        _webshop_token_weight(token) for token in specific_instruction_tokens if token in title_tokens
    )
    specific_metadata_weight = sum(
        _webshop_token_weight(token) for token in specific_instruction_tokens if token in all_tokens
    )

    numeric_instruction_tokens = {
        token for token in instruction_tokens if token.isdigit() or re.fullmatch(r"\d+(?:\.\d+)?", token)
    }
    numeric_hit_count = sum(1 for token in numeric_instruction_tokens if token in all_tokens)
    price_score = _webshop_price_score(price, price_upper)
    attribute_hits = _webshop_attribute_hits(instruction, instruction_set, product_dict)
    option_hits = _webshop_option_hits(instruction, instruction_set, product_dict)
    query_overlap = _webshop_query_overlap(instruction_set, product_dict)

    title_overlap = matched_title_weight / max(instruction_weight_total, 1.0)
    metadata_overlap = matched_metadata_weight / max(instruction_weight_total, 1.0)
    title_precision = matched_title_weight / max(title_weight_total, 1.0)
    metadata_precision = matched_metadata_weight / max(metadata_weight_total, 1.0)
    specific_title_overlap = specific_title_weight / max(specific_weight_total, 1.0)
    specific_metadata_overlap = specific_metadata_weight / max(specific_weight_total, 1.0)
    numeric_coverage = numeric_hit_count / max(len(numeric_instruction_tokens), 1)
    price_within_budget = float(price is not None and price_upper is not None and price <= price_upper)
    price_missing = float(price is None)

    features = {
        "bias": 1.0,
        "title_overlap": title_overlap,
        "metadata_overlap": metadata_overlap,
        "title_precision": title_precision,
        "metadata_precision": metadata_precision,
        "specific_title_overlap": specific_title_overlap,
        "specific_metadata_overlap": specific_metadata_overlap,
        "attribute_hits": min(attribute_hits, 4) / 4.0,
        "option_hits": min(option_hits, 3) / 3.0,
        "query_overlap": query_overlap,
        "price_score": price_score,
        "price_within_budget": price_within_budget,
        "price_missing": price_missing,
        "rank_prior": -float(search_rank) / 10.0,
        "rank_reciprocal": 1.0 / (1.0 + float(search_rank)),
        "numeric_coverage": numeric_coverage,
    }
    return features, {
        "title": title_text[:160],
        "rank": search_rank,
        "price": price,
        "title_overlap": round(title_overlap, 4),
        "metadata_overlap": round(metadata_overlap, 4),
        "title_precision": round(title_precision, 4),
        "metadata_precision": round(metadata_precision, 4),
        "specific_title_overlap": round(specific_title_overlap, 4),
        "specific_metadata_overlap": round(specific_metadata_overlap, 4),
        "attribute_hits": attribute_hits,
        "option_hits": option_hits,
        "query_overlap": round(query_overlap, 4),
        "price_score": round(price_score, 4),
        "numeric_coverage": round(numeric_coverage, 4),
    }


def _webshop_product_metadata_fields(product: dict[str, Any]) -> list[str]:
    fields: list[str] = []
    for key in ("Title", "name", "query", "category", "product_category"):
        value = product.get(key)
        if value:
            fields.append(str(value))

    for attribute in product.get("Attributes") or []:
        fields.append(str(attribute))
    bullet_points = product.get("BulletPoints") or []
    if isinstance(bullet_points, str):
        bullet_points = [bullet_points]
    for bullet in bullet_points[:6]:
        fields.append(str(bullet))

    options = product.get("options") or {}
    if isinstance(options, dict):
        for option_name, values in options.items():
            fields.append(str(option_name))
            for value in list(values or [])[:30]:
                fields.append(str(value))

    description = product.get("Description")
    if description:
        fields.append(str(description)[:500])
    return fields


def _webshop_attribute_hits(
    instruction: str,
    instruction_tokens: set[str],
    product: dict[str, Any],
) -> int:
    normalized_instruction = _webshop_normalized_text(instruction)
    hits = 0
    for attribute in product.get("Attributes") or []:
        attribute_text = str(attribute)
        attribute_tokens = set(_webshop_relevance_tokens(attribute_text))
        if not attribute_tokens:
            continue
        overlap = len(attribute_tokens & instruction_tokens) / len(attribute_tokens)
        if _webshop_normalized_text(attribute_text) in normalized_instruction or overlap >= 0.75:
            hits += 1
    return hits


def _webshop_option_hits(
    instruction: str,
    instruction_tokens: set[str],
    product: dict[str, Any],
) -> int:
    options = product.get("options") or {}
    if not isinstance(options, dict):
        return 0

    normalized_instruction = _webshop_normalized_text(instruction)
    hits = 0
    seen: set[str] = set()
    for values in options.values():
        for value in values or []:
            option_text = str(value)
            normalized_option = _webshop_normalized_text(option_text)
            if not normalized_option or normalized_option in seen:
                continue
            seen.add(normalized_option)
            option_tokens = set(_webshop_relevance_tokens(option_text))
            if not option_tokens:
                continue
            overlap = len(option_tokens & instruction_tokens) / len(option_tokens)
            has_specific_match = any(token.isdigit() or len(token) >= 4 for token in option_tokens & instruction_tokens)
            if (
                normalized_option in normalized_instruction
                or option_tokens <= instruction_tokens
                or (overlap >= 0.8 and has_specific_match)
            ):
                hits += 1
    return hits


def _webshop_query_overlap(instruction_tokens: set[str], product: dict[str, Any]) -> float:
    query_tokens = set(
        _webshop_relevance_tokens(
            " ".join(str(product.get(key) or "") for key in ("query", "name", "product_category"))
        )
    )
    if not query_tokens:
        return 0.0
    return len(query_tokens & instruction_tokens) / len(query_tokens)


def _webshop_relevance_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower()):
        raw_parts = [raw]
        compact_measure = re.fullmatch(r"(\d+(?:\.\d+)?)([a-z]+)", raw)
        if compact_measure is not None:
            raw_parts = [compact_measure.group(1), compact_measure.group(2)]
        for part in raw_parts:
            token = _WEBSHOP_NUMBER_WORDS.get(part, part)
            token = _WEBSHOP_TOKEN_ALIASES.get(token, token)
            if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
                token = token[:-1]
            if token in _WEBSHOP_RELEVANCE_STOPWORDS:
                continue
            if len(token) <= 1 and not token.isdigit():
                continue
            tokens.append(token)
    return tokens


def _webshop_token_weight(token: str) -> float:
    if token.isdigit() or re.fullmatch(r"\d+(?:\.\d+)?", token):
        return 1.6
    if token in {"ounce", "pound", "inch", "pack", "count", "piece", "size", "color"}:
        return 1.35
    if len(token) >= 7:
        return 1.2
    return 1.0


def _webshop_normalized_text(text: str) -> str:
    return " ".join(_webshop_relevance_tokens(text))


def _webshop_instruction_price_upper(instruction: str) -> float | None:
    patterns = (
        r"\bprice\s+lower\s+than\s+\$?(?P<price>\d+(?:\.\d+)?)",
        r"\bpriced?\s+(?:under|below|less\s+than)\s+\$?(?P<price>\d+(?:\.\d+)?)",
        r"\b(?:under|below|less\s+than)\s+\$?(?P<price>\d+(?:\.\d+)?)",
    )
    for pattern in patterns:
        match = re.search(pattern, instruction, flags=re.IGNORECASE)
        if match is not None:
            return float(match.group("price"))
    return None


def _webshop_parse_price(price_text: str) -> float | None:
    numbers = re.findall(r"\d+(?:\.\d+)?", price_text)
    if not numbers:
        return None
    return float(numbers[0])


def _webshop_price_score(price: float | None, price_upper: float | None) -> float:
    if price is None or price_upper is None:
        return 0.0
    if price <= price_upper:
        return 0.45
    excess = (price - price_upper) / max(price_upper, 1.0)
    return -min(3.0, 1.0 + 4.0 * excess)


def _parse_webshop_click_choice(raw_choice: str, candidates: list[str]) -> str | None:
    choice = raw_choice.strip()
    if not choice:
        return None
    if "Action:" in choice:
        action = _extract_action_or_none(choice)
        if action is not None:
            lowered = re.sub(r"\s+", " ", action.strip().lower())
            if lowered.startswith("click["):
                choice = lowered.removeprefix("click[").rstrip("]").strip()

    first_line = next((line.strip() for line in choice.splitlines() if line.strip()), choice)
    index_match = re.fullmatch(r"(?:candidate\s*)?#?\s*(\d+)\.?", first_line, flags=re.IGNORECASE)
    if index_match is None:
        index_match = re.search(r"\b(\d+)\b", first_line)
    if index_match is not None:
        index = int(index_match.group(1))
        if 0 <= index < len(candidates):
            return candidates[index]

    normalized_choice = _normalize_webshop_click_value(first_line.strip().strip("\"'`"))
    for candidate in candidates:
        normalized_candidate = _normalize_webshop_click_value(candidate)
        if normalized_choice == normalized_candidate:
            return candidate

    lowered_full = _normalize_webshop_click_value(choice)
    for candidate in candidates:
        normalized_candidate = _normalize_webshop_click_value(candidate)
        if normalized_candidate and normalized_candidate in lowered_full:
            return candidate
    return None


def _webshop_noop_click_values(history: list[dict[str, str]]) -> set[str]:
    latest_user_index = None
    for index in range(len(history) - 1, -1, -1):
        if history[index].get("role") == "user":
            latest_user_index = index
            break
    if latest_user_index is None:
        return set()

    previous_user_index = None
    for index in range(latest_user_index - 1, -1, -1):
        if history[index].get("role") == "user":
            previous_user_index = index
            break
    if previous_user_index is None:
        return set()

    latest_user = history[latest_user_index].get("content", "")
    previous_user = history[previous_user_index].get("content", "")
    if _normalize_webshop_observation(latest_user) != _normalize_webshop_observation(previous_user):
        return set()

    previous_action = None
    for index in range(latest_user_index - 1, previous_user_index, -1):
        if history[index].get("role") != "assistant":
            continue
        previous_action = _extract_action_or_none(history[index].get("content", ""))
        if previous_action is not None:
            break
    if previous_action is None:
        return set()

    lowered = re.sub(r"\s+", " ", previous_action.strip().lower())
    if not lowered.startswith("click["):
        return set()
    payload = _normalize_webshop_click_value(lowered.removeprefix("click[").rstrip("]"))
    if not payload or payload == "buy now":
        return set()
    return {payload}


def _normalize_webshop_observation(content: str) -> str:
    return re.sub(r"\s+", " ", content.strip().lower())


def _normalize_webshop_click_value(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def _webshop_result_click_candidates(content: str) -> list[str]:
    if not _is_webshop_results_page(content):
        return []
    segments = _webshop_segments(content)
    candidates = [segment for segment in segments if _ASIN_RE.fullmatch(segment)]
    if candidates:
        return candidates
    return [segment for segment in segments if segment in {"Next >", "< Prev"}]


def _webshop_non_buy_click_candidates(content: str) -> list[str]:
    segments = _webshop_segments(content)
    lower_segments = [segment.lower() for segment in segments]
    if "back to search" in lower_segments:
        segments = segments[lower_segments.index("back to search") + 1 :]
    high_priority: list[str] = []
    low_priority: list[str] = []
    low_priority_values = {item.lower() for item in _WEBSHOP_LOW_PRIORITY_CLICKABLES}
    for segment in segments:
        lower = segment.lower()
        if not _is_webshop_non_buy_click_candidate(segment):
            continue
        if segment in _WEBSHOP_LOW_PRIORITY_CLICKABLES:
            low_priority.append(segment)
        elif lower in low_priority_values:
            low_priority.append(segment)
        else:
            high_priority.append(segment)
    return [*high_priority, *low_priority]


def _is_webshop_non_buy_click_candidate(segment: str) -> bool:
    lower = segment.lower()
    if not segment or lower == "buy now":
        return False
    if lower in {"back to search", "search", "instruction:", "observation: instruction:"}:
        return False
    if lower in _WEBSHOP_ATTRIBUTE_LABELS:
        return False
    if _ASIN_RE.fullmatch(segment):
        return False
    if _PRICE_RE.fullmatch(segment) or lower.startswith(("price:", "rating:", "page ")):
        return False
    if "total results" in lower or lower.startswith(("observation:", "webshop")):
        return False
    # Long catalogue text is usually a product title/description rather than a click target.
    return len(segment) <= 90


def _webshop_search_query(content: str) -> str:
    instruction = _webshop_instruction(content)
    query = re.sub(r"\b(price|priced?)\s+lower\s+than\s+\d+(?:\.\d+)?\s+dollars?\b", "", instruction, flags=re.IGNORECASE)
    query = re.sub(r"\b(price|priced?)\s*<\s*\$?\d+(?:\.\d+)?\b", "", query, flags=re.IGNORECASE)
    query = re.sub(r"\b(price|priced?)\s+(?:under|below|less\s+than)\s+\$?\d+(?:\.\d+)?\s*dollars?\b", "", query, flags=re.IGNORECASE)
    query = re.sub(r"\bunder\s+\$?\d+(?:\.\d+)?\b", "", query, flags=re.IGNORECASE)
    query = re.sub(r"\b(and|with|that|has|have|need|needs|i would like|i am looking for|find)\b", " ", query, flags=re.IGNORECASE)
    query = re.sub(r"[^A-Za-z0-9.]+", " ", query)
    query = re.sub(r"\s+", " ", query).strip()
    return query[:120] or "product"


def _webshop_last_search_query(history: list[dict[str, str]]) -> str:
    for item in reversed(history):
        if item.get("role") != "assistant":
            continue
        action = _extract_action_or_none(item.get("content", ""))
        if action is None:
            continue
        lowered = action.strip().lower()
        if not lowered.startswith("search["):
            continue
        return action.strip()[len("search[") :].rstrip("]").strip()
    return ""


def _webshop_navigation_budget(product_candidate_limit: int) -> int:
    # WebShop result pages expose ten products per page. This budget is the
    # maximum number of "Next >" clicks needed to reach the configured pool.
    return max(0, (max(1, int(product_candidate_limit)) - 1) // 10)


def _webshop_instruction(content: str) -> str:
    segments = _webshop_segments(content)
    for index, segment in enumerate(segments[:-1]):
        if "instruction:" in segment.lower():
            return segments[index + 1]
    return ""


def _webshop_has_buy_now(content: str) -> bool:
    return any(segment.lower() == "buy now" for segment in _webshop_segments(content))


def _is_webshop_results_page(content: str) -> bool:
    return any(
        segment.lower().startswith("page ") or "total results" in segment.lower()
        for segment in _webshop_segments(content)
    )


def _is_webshop_search_page(content: str) -> bool:
    segments = _webshop_segments(content)
    lower_segments = [segment.lower() for segment in segments]
    if not segments or lower_segments[-1] != "search":
        return False
    if any(segment in {"back to search"} for segment in lower_segments):
        return False
    return any("webshop" in segment for segment in lower_segments[:1]) or any(
        "instruction:" in segment for segment in lower_segments
    )


def _webshop_segments(content: str) -> list[str]:
    return [segment.strip() for segment in re.split(r"\s*\[SEP\]\s*", content) if segment.strip()]


def _config_name(name: str) -> str:
    normalized = name.strip().lower().replace("-", "_")
    if normalized in {"science_world", "scienceworld", "sciworld"}:
        return "scienceworld"
    if normalized in {
        "scienceworldrefined",
        "scienceworld_refined",
        "science_world_refined",
        "sciworldrefined",
        "sciworld_refined",
        "sci_world_refined",
    }:
        return "scienceworld"
    if normalized in {
        "scienceworldphase",
        "scienceworld_phase",
        "science_world_phase",
        "sciworldphase",
        "sciworld_phase",
        "sci_world_phase",
    }:
        return "scienceworld"
    if normalized in {"alf_world", "alfworld"}:
        return "alfworld"
    if normalized in {"alfworldrefined", "alfworld_refined", "alf_world_refined"}:
        return "alfworld"
    if normalized in {"alfworldphase", "alfworld_phase", "alf_world_phase"}:
        return "alfworld"
    return "webshop" if normalized in {"web_shop", "webshop"} else normalized


def _display_benchmark(name: str) -> str:
    config_name = _config_name(name)
    if config_name == "webshop":
        return "WebShop"
    if config_name == "scienceworld":
        normalized = name.strip().lower().replace("-", "_")
        if "phase" in normalized:
            return "ScienceWorldPhase"
        if "refined" in normalized:
            return "ScienceWorldRefined"
        return "ScienceWorld"
    if config_name == "alfworld":
        normalized = name.strip().lower().replace("-", "_")
        if "phase" in normalized:
            return "ALFWorldPhase"
        if "refined" in normalized:
            return "ALFWorldRefined"
        return "ALFWorld"
    return name


if __name__ == "__main__":
    main()
