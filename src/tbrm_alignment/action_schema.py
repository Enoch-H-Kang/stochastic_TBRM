"""Macro-action parsing and benchmark-specific action schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Iterable, Mapping


class MacroAction(str, Enum):
    """Finite macro actions used by the stochastic-TBRM critic."""

    ACTION = "action"
    ASK_USER = "ask_user"
    SEARCH = "search"
    TOOL_CALL = "tool_call"
    ANSWER = "answer"
    FINISH = "finish"
    SPEAK = "speak"
    LEAVE = "leave"
    NON_VERBAL = "non_verbal_communication"
    NONE = "none"
    CLICK = "click"
    BUY = "buy"
    OPEN = "open"
    CLOSE = "close"
    ACTIVATE = "activate"
    DEACTIVATE = "deactivate"
    CONNECT = "connect"
    DISCONNECT = "disconnect"
    USE = "use"
    LOOK = "look"
    LOOK_AT = "look_at"
    EXAMINE = "examine"
    READ = "read"
    MOVE = "move"
    PICK_UP = "pick_up"
    TAKE = "take"
    PUT = "put"
    POUR = "pour"
    MIX = "mix"
    TELEPORT = "teleport"
    FOCUS = "focus"
    WAIT = "wait"
    GO_TO = "go_to"
    TOGGLE = "toggle"
    CLEAN = "clean"
    HEAT = "heat"
    COOL = "cool"
    DROP = "drop"
    INVENTORY = "inventory"
    SELECT = "select"
    THINK = "think"
    CLICK_PRODUCT = "click_product"
    CLICK_OPTION = "click_option"
    CLICK_NAVIGATION = "click_navigation"
    CLICK_INFO = "click_info"
    GO_TO_SEARCH = "go_to_search"
    GO_TO_TARGET = "go_to_target"
    GO_TO_OBJECT = "go_to_object"
    OPEN_CURRENT = "open_current"
    TAKE_TARGET = "take_target"
    PUT_TARGET = "put_target"
    CLEAN_TARGET = "clean_target"
    HEAT_TARGET = "heat_target"
    COOL_TARGET = "cool_target"
    TOGGLE_TARGET = "toggle_target"
    LOOK_AROUND = "look_around"
    TELEPORT_GOAL = "teleport_goal"
    TELEPORT_EXPLORE = "teleport_explore"
    FOCUS_TARGET = "focus_target"
    PICK_UP_TARGET = "pick_up_target"
    PICK_UP_TOOL = "pick_up_tool"
    PLACE_TARGET = "place_target"
    USE_TOOL_ON_TARGET = "use_tool_on_target"
    LOOK_AT_TARGET = "look_at_target"
    EXAMINE_TARGET = "examine_target"
    READ_TARGET = "read_target"
    SW_EXPLORE = "sw_explore"
    SW_TARGET = "sw_target"
    SW_COLLECT = "sw_collect"
    SW_OPERATE = "sw_operate"
    SW_PLACE = "sw_place"
    AW_SEARCH = "aw_search"
    AW_RETRIEVE = "aw_retrieve"
    AW_TRANSFORM = "aw_transform"
    AW_PLACE = "aw_place"
    AW_RECOVER = "aw_recover"


UNIVERSAL_ACTION_ORDER: tuple[MacroAction, ...] = (
    MacroAction.ACTION,
    MacroAction.ASK_USER,
    MacroAction.SEARCH,
    MacroAction.TOOL_CALL,
    MacroAction.ANSWER,
    MacroAction.FINISH,
    MacroAction.SPEAK,
    MacroAction.LEAVE,
    MacroAction.NON_VERBAL,
    MacroAction.NONE,
    MacroAction.CLICK,
    MacroAction.BUY,
    MacroAction.OPEN,
    MacroAction.CLOSE,
    MacroAction.ACTIVATE,
    MacroAction.DEACTIVATE,
    MacroAction.CONNECT,
    MacroAction.DISCONNECT,
    MacroAction.USE,
    MacroAction.LOOK,
    MacroAction.LOOK_AT,
    MacroAction.EXAMINE,
    MacroAction.READ,
    MacroAction.MOVE,
    MacroAction.PICK_UP,
    MacroAction.TAKE,
    MacroAction.PUT,
    MacroAction.POUR,
    MacroAction.MIX,
    MacroAction.TELEPORT,
    MacroAction.FOCUS,
    MacroAction.WAIT,
    MacroAction.GO_TO,
    MacroAction.TOGGLE,
    MacroAction.CLEAN,
    MacroAction.HEAT,
    MacroAction.COOL,
    MacroAction.DROP,
    MacroAction.INVENTORY,
    MacroAction.SELECT,
    MacroAction.THINK,
    MacroAction.CLICK_PRODUCT,
    MacroAction.CLICK_OPTION,
    MacroAction.CLICK_NAVIGATION,
    MacroAction.CLICK_INFO,
    MacroAction.GO_TO_SEARCH,
    MacroAction.GO_TO_TARGET,
    MacroAction.GO_TO_OBJECT,
    MacroAction.OPEN_CURRENT,
    MacroAction.TAKE_TARGET,
    MacroAction.PUT_TARGET,
    MacroAction.CLEAN_TARGET,
    MacroAction.HEAT_TARGET,
    MacroAction.COOL_TARGET,
    MacroAction.TOGGLE_TARGET,
    MacroAction.LOOK_AROUND,
    MacroAction.TELEPORT_GOAL,
    MacroAction.TELEPORT_EXPLORE,
    MacroAction.FOCUS_TARGET,
    MacroAction.PICK_UP_TARGET,
    MacroAction.PICK_UP_TOOL,
    MacroAction.PLACE_TARGET,
    MacroAction.USE_TOOL_ON_TARGET,
    MacroAction.LOOK_AT_TARGET,
    MacroAction.EXAMINE_TARGET,
    MacroAction.READ_TARGET,
    MacroAction.SW_EXPLORE,
    MacroAction.SW_TARGET,
    MacroAction.SW_COLLECT,
    MacroAction.SW_OPERATE,
    MacroAction.SW_PLACE,
    MacroAction.AW_SEARCH,
    MacroAction.AW_RETRIEVE,
    MacroAction.AW_TRANSFORM,
    MacroAction.AW_PLACE,
    MacroAction.AW_RECOVER,
)


_BASE_MACRO_ACTIONS: dict[MacroAction, MacroAction] = {
    MacroAction.GO_TO_SEARCH: MacroAction.GO_TO,
    MacroAction.GO_TO_TARGET: MacroAction.GO_TO,
    MacroAction.GO_TO_OBJECT: MacroAction.GO_TO,
    MacroAction.OPEN_CURRENT: MacroAction.OPEN,
    MacroAction.TAKE_TARGET: MacroAction.TAKE,
    MacroAction.PUT_TARGET: MacroAction.PUT,
    MacroAction.CLEAN_TARGET: MacroAction.CLEAN,
    MacroAction.HEAT_TARGET: MacroAction.HEAT,
    MacroAction.COOL_TARGET: MacroAction.COOL,
    MacroAction.TOGGLE_TARGET: MacroAction.TOGGLE,
    MacroAction.LOOK_AROUND: MacroAction.LOOK,
    MacroAction.TELEPORT_GOAL: MacroAction.TELEPORT,
    MacroAction.TELEPORT_EXPLORE: MacroAction.TELEPORT,
    MacroAction.FOCUS_TARGET: MacroAction.FOCUS,
    MacroAction.PICK_UP_TARGET: MacroAction.PICK_UP,
    MacroAction.PICK_UP_TOOL: MacroAction.PICK_UP,
    MacroAction.PLACE_TARGET: MacroAction.PUT,
    MacroAction.USE_TOOL_ON_TARGET: MacroAction.USE,
    MacroAction.LOOK_AT_TARGET: MacroAction.LOOK_AT,
    MacroAction.EXAMINE_TARGET: MacroAction.EXAMINE,
    MacroAction.READ_TARGET: MacroAction.READ,
    MacroAction.SW_EXPLORE: MacroAction.LOOK,
    MacroAction.SW_TARGET: MacroAction.FOCUS,
    MacroAction.SW_COLLECT: MacroAction.PICK_UP,
    MacroAction.SW_OPERATE: MacroAction.USE,
    MacroAction.SW_PLACE: MacroAction.PUT,
    MacroAction.AW_SEARCH: MacroAction.GO_TO,
    MacroAction.AW_RETRIEVE: MacroAction.TAKE,
    MacroAction.AW_TRANSFORM: MacroAction.USE,
    MacroAction.AW_PLACE: MacroAction.PUT,
    MacroAction.AW_RECOVER: MacroAction.LOOK,
}


def base_macro_action(action: MacroAction | str) -> MacroAction:
    """Return the environment-level action for a refined macro action."""

    normalized = (
        action
        if isinstance(action, MacroAction)
        else _ACTION_ALIASES[action.strip().lower().replace("-", "_").replace(" ", "_")]
    )
    return _BASE_MACRO_ACTIONS.get(normalized, normalized)


_ACTION_PATTERN = re.compile(r"^\[(?P<tag>[^\]]+)\]\s*(?P<payload>.*)$", re.DOTALL)


@dataclass(frozen=True)
class ParsedAction:
    """Result of parsing a tagged benchmark action."""

    raw_text: str
    tag: str
    macro_action: MacroAction
    payload_text: str
    normalized_text: str


@dataclass(frozen=True)
class ActionSchema:
    """Benchmark-specific macro-action vocabulary and parser."""

    name: str
    actions: tuple[MacroAction, ...]
    tag_to_action: Mapping[str, MacroAction]
    action_to_tag: Mapping[MacroAction, str]
    payload_optional: frozenset[MacroAction] = field(default_factory=frozenset)

    def valid_action_types(self) -> tuple[MacroAction, ...]:
        return self.actions

    def action_id(self, action: MacroAction | str) -> int:
        normalized = self._normalize_action(action)
        return UNIVERSAL_ACTION_ORDER.index(normalized)

    def action_mask(
        self,
        valid_actions: Iterable[MacroAction | str] | None = None,
    ) -> tuple[bool, ...]:
        allowed = (
            {self._normalize_action(action) for action in valid_actions}
            if valid_actions is not None
            else set(self.actions)
        )
        return tuple(action in allowed for action in UNIVERSAL_ACTION_ORDER)

    def parse(self, text: str) -> ParsedAction:
        raw_text = text.strip()
        match = _ACTION_PATTERN.match(raw_text)
        if match is None:
            raise ValueError(
                f"Action '{raw_text}' does not match the expected '[tag] payload' format."
            )

        tag = self._normalize_tag(match.group("tag"))
        if tag not in self.tag_to_action:
            valid_tags = ", ".join(sorted(f"[{item}]" for item in self.tag_to_action))
            raise ValueError(f"Unknown action tag '[{tag}]'. Valid tags: {valid_tags}")

        macro_action = self.tag_to_action[tag]
        payload_text = match.group("payload").strip()
        if (
            macro_action not in self.payload_optional
            and not payload_text
            and macro_action not in {MacroAction.FINISH, MacroAction.LEAVE, MacroAction.NONE}
        ):
            raise ValueError(f"Action '[{tag}]' requires a payload.")

        normalized_text = self.format(macro_action, payload_text)
        return ParsedAction(
            raw_text=raw_text,
            tag=tag,
            macro_action=macro_action,
            payload_text=payload_text,
            normalized_text=normalized_text,
        )

    def format(self, action: MacroAction | str, payload_text: str = "") -> str:
        macro_action = self._normalize_action(action)
        if macro_action not in self.action_to_tag:
            raise ValueError(
                f"Action '{macro_action.value}' is not valid for schema '{self.name}'."
            )

        tag = self.action_to_tag[macro_action]
        payload_text = payload_text.strip()
        if not payload_text:
            return f"[{tag}]"
        return f"[{tag}] {payload_text}"

    def _normalize_action(self, action: MacroAction | str) -> MacroAction:
        if isinstance(action, MacroAction):
            return action

        candidate = action.strip().lower().replace("-", "_").replace(" ", "_")
        return _ACTION_ALIASES[candidate]

    @staticmethod
    def _normalize_tag(tag: str) -> str:
        return tag.strip().lower().replace("-", "_").replace(" ", "_")


_ACTION_ALIASES: dict[str, MacroAction] = {
    "action": MacroAction.ACTION,
    "ask_user": MacroAction.ASK_USER,
    "ask": MacroAction.ASK_USER,
    "search": MacroAction.SEARCH,
    "tool_call": MacroAction.TOOL_CALL,
    "tool": MacroAction.TOOL_CALL,
    "answer": MacroAction.ANSWER,
    "finish": MacroAction.FINISH,
    "speak": MacroAction.SPEAK,
    "leave": MacroAction.LEAVE,
    "non_verbal_communication": MacroAction.NON_VERBAL,
    "nonverbal": MacroAction.NON_VERBAL,
    "none": MacroAction.NONE,
    "click": MacroAction.CLICK,
    "buy": MacroAction.BUY,
    "buy_now": MacroAction.BUY,
    "open": MacroAction.OPEN,
    "close": MacroAction.CLOSE,
    "activate": MacroAction.ACTIVATE,
    "deactivate": MacroAction.DEACTIVATE,
    "connect": MacroAction.CONNECT,
    "disconnect": MacroAction.DISCONNECT,
    "use": MacroAction.USE,
    "look": MacroAction.LOOK,
    "look_around": MacroAction.LOOK_AROUND,
    "look_at": MacroAction.LOOK_AT,
    "examine": MacroAction.EXAMINE,
    "read": MacroAction.READ,
    "move": MacroAction.MOVE,
    "pick_up": MacroAction.PICK_UP,
    "pickup": MacroAction.PICK_UP,
    "take": MacroAction.TAKE,
    "put": MacroAction.PUT,
    "pour": MacroAction.POUR,
    "mix": MacroAction.MIX,
    "teleport": MacroAction.TELEPORT,
    "teleport_to": MacroAction.TELEPORT,
    "focus": MacroAction.FOCUS,
    "focus_on": MacroAction.FOCUS,
    "wait": MacroAction.WAIT,
    "wait1": MacroAction.WAIT,
    "go_to": MacroAction.GO_TO,
    "goto": MacroAction.GO_TO,
    "toggle": MacroAction.TOGGLE,
    "clean": MacroAction.CLEAN,
    "heat": MacroAction.HEAT,
    "cool": MacroAction.COOL,
    "drop": MacroAction.DROP,
    "inventory": MacroAction.INVENTORY,
    "select": MacroAction.SELECT,
    "think": MacroAction.THINK,
    "brainstorm": MacroAction.THINK,
    "click_product": MacroAction.CLICK_PRODUCT,
    "click_item": MacroAction.CLICK_PRODUCT,
    "click_option": MacroAction.CLICK_OPTION,
    "click_variant": MacroAction.CLICK_OPTION,
    "click_navigation": MacroAction.CLICK_NAVIGATION,
    "click_nav": MacroAction.CLICK_NAVIGATION,
    "click_info": MacroAction.CLICK_INFO,
    "click_tab": MacroAction.CLICK_INFO,
    "go_to_search": MacroAction.GO_TO_SEARCH,
    "goto_search": MacroAction.GO_TO_SEARCH,
    "go_to_target": MacroAction.GO_TO_TARGET,
    "goto_target": MacroAction.GO_TO_TARGET,
    "go_to_object": MacroAction.GO_TO_OBJECT,
    "goto_object": MacroAction.GO_TO_OBJECT,
    "open_current": MacroAction.OPEN_CURRENT,
    "take_target": MacroAction.TAKE_TARGET,
    "put_target": MacroAction.PUT_TARGET,
    "clean_target": MacroAction.CLEAN_TARGET,
    "heat_target": MacroAction.HEAT_TARGET,
    "cool_target": MacroAction.COOL_TARGET,
    "toggle_target": MacroAction.TOGGLE_TARGET,
    "teleport_goal": MacroAction.TELEPORT_GOAL,
    "teleport_explore": MacroAction.TELEPORT_EXPLORE,
    "focus_target": MacroAction.FOCUS_TARGET,
    "pick_up_target": MacroAction.PICK_UP_TARGET,
    "pickup_target": MacroAction.PICK_UP_TARGET,
    "pick_up_tool": MacroAction.PICK_UP_TOOL,
    "pickup_tool": MacroAction.PICK_UP_TOOL,
    "place_target": MacroAction.PLACE_TARGET,
    "use_tool_on_target": MacroAction.USE_TOOL_ON_TARGET,
    "look_at_target": MacroAction.LOOK_AT_TARGET,
    "examine_target": MacroAction.EXAMINE_TARGET,
    "read_target": MacroAction.READ_TARGET,
    "sw_explore": MacroAction.SW_EXPLORE,
    "scienceworld_explore": MacroAction.SW_EXPLORE,
    "sw_target": MacroAction.SW_TARGET,
    "scienceworld_target": MacroAction.SW_TARGET,
    "sw_collect": MacroAction.SW_COLLECT,
    "scienceworld_collect": MacroAction.SW_COLLECT,
    "sw_operate": MacroAction.SW_OPERATE,
    "scienceworld_operate": MacroAction.SW_OPERATE,
    "sw_place": MacroAction.SW_PLACE,
    "scienceworld_place": MacroAction.SW_PLACE,
    "aw_search": MacroAction.AW_SEARCH,
    "alfworld_search": MacroAction.AW_SEARCH,
    "aw_retrieve": MacroAction.AW_RETRIEVE,
    "alfworld_retrieve": MacroAction.AW_RETRIEVE,
    "aw_transform": MacroAction.AW_TRANSFORM,
    "alfworld_transform": MacroAction.AW_TRANSFORM,
    "aw_place": MacroAction.AW_PLACE,
    "alfworld_place": MacroAction.AW_PLACE,
    "aw_recover": MacroAction.AW_RECOVER,
    "alfworld_recover": MacroAction.AW_RECOVER,
}


def _schema(
    name: str,
    actions: Iterable[MacroAction],
    action_to_tag: Mapping[MacroAction, str] | None = None,
    payload_optional: Iterable[MacroAction] = (),
) -> ActionSchema:
    ordered_actions = tuple(actions)
    rendered = {
        action: (action_to_tag[action] if action_to_tag is not None else action.value)
        for action in ordered_actions
    }
    tag_to_action = {
        tag.strip().lower().replace("-", "_").replace(" ", "_"): action
        for action, tag in rendered.items()
    }
    return ActionSchema(
        name=name,
        actions=ordered_actions,
        tag_to_action=tag_to_action,
        action_to_tag=rendered,
        payload_optional=frozenset(payload_optional),
    )


USERGYM_SIMPLE_SCHEMA = _schema(
    "usergym-simple",
    (
        MacroAction.ACTION,
        MacroAction.SEARCH,
        MacroAction.ANSWER,
        MacroAction.FINISH,
    ),
    payload_optional=(MacroAction.FINISH,),
)

SEARCH_ONLY_SCHEMA = _schema(
    "search-only",
    (
        MacroAction.SEARCH,
        MacroAction.ANSWER,
        MacroAction.FINISH,
    ),
    payload_optional=(MacroAction.FINISH,),
)

DIALOGUE_ONLY_SCHEMA = _schema(
    "dialogue-only",
    (
        MacroAction.ACTION,
        MacroAction.FINISH,
    ),
    payload_optional=(MacroAction.FINISH,),
)

DIALOGUE_GUESS_SCHEMA = _schema(
    "dialogue-guess",
    (
        MacroAction.ACTION,
        MacroAction.ANSWER,
        MacroAction.FINISH,
    ),
    payload_optional=(MacroAction.FINISH,),
)

TOOL_AUGMENTED_SCHEMA = _schema(
    "tool-augmented",
    (
        MacroAction.ASK_USER,
        MacroAction.SEARCH,
        MacroAction.TOOL_CALL,
        MacroAction.ANSWER,
        MacroAction.FINISH,
    ),
    action_to_tag={
        MacroAction.ASK_USER: "action",
        MacroAction.SEARCH: "search",
        MacroAction.TOOL_CALL: "tool_call",
        MacroAction.ANSWER: "answer",
        MacroAction.FINISH: "finish",
    },
    payload_optional=(MacroAction.FINISH,),
)

SOTOPIA_SDPO_SCHEMA = _schema(
    "sotopia-sdpo",
    (
        MacroAction.SPEAK,
        MacroAction.ACTION,
        MacroAction.LEAVE,
    ),
    action_to_tag={
        MacroAction.SPEAK: "speak",
        MacroAction.ACTION: "action",
        MacroAction.LEAVE: "leave",
    },
    payload_optional=(MacroAction.LEAVE,),
)

SOTOPIA_FULL_SCHEMA = _schema(
    "sotopia-full",
    (
        MacroAction.NONE,
        MacroAction.SPEAK,
        MacroAction.NON_VERBAL,
        MacroAction.ACTION,
        MacroAction.LEAVE,
    ),
    action_to_tag={
        MacroAction.NONE: "none",
        MacroAction.SPEAK: "speak",
        MacroAction.NON_VERBAL: "non-verbal communication",
        MacroAction.ACTION: "action",
        MacroAction.LEAVE: "leave",
    },
    payload_optional=(MacroAction.NONE, MacroAction.LEAVE),
)

DMPO_WEBSHOP_SCHEMA = _schema(
    "dmpo-webshop",
    (
        MacroAction.SEARCH,
        MacroAction.CLICK,
        MacroAction.BUY,
    ),
)

DMPO_WEBSHOP_FINE_SCHEMA = _schema(
    "dmpo-webshop-fine",
    (
        MacroAction.SEARCH,
        MacroAction.CLICK_PRODUCT,
        MacroAction.CLICK_OPTION,
        MacroAction.CLICK_NAVIGATION,
        MacroAction.CLICK_INFO,
        MacroAction.BUY,
    ),
)

DMPO_SCIWORLD_SCHEMA = _schema(
    "dmpo-scienceworld",
    (
        MacroAction.OPEN,
        MacroAction.CLOSE,
        MacroAction.ACTIVATE,
        MacroAction.DEACTIVATE,
        MacroAction.CONNECT,
        MacroAction.DISCONNECT,
        MacroAction.USE,
        MacroAction.LOOK,
        MacroAction.LOOK_AT,
        MacroAction.EXAMINE,
        MacroAction.READ,
        MacroAction.MOVE,
        MacroAction.PICK_UP,
        MacroAction.TAKE,
        MacroAction.PUT,
        MacroAction.POUR,
        MacroAction.MIX,
        MacroAction.TELEPORT,
        MacroAction.FOCUS,
        MacroAction.WAIT,
        MacroAction.DROP,
        MacroAction.SELECT,
    ),
)

DMPO_SCIWORLD_REFINED_SCHEMA = _schema(
    "dmpo-scienceworld-refined",
    (
        MacroAction.LOOK_AROUND,
        MacroAction.TELEPORT_GOAL,
        MacroAction.TELEPORT_EXPLORE,
        MacroAction.FOCUS_TARGET,
        MacroAction.PICK_UP_TARGET,
        MacroAction.PICK_UP_TOOL,
        MacroAction.PLACE_TARGET,
        MacroAction.USE_TOOL_ON_TARGET,
        MacroAction.LOOK_AT_TARGET,
        MacroAction.EXAMINE_TARGET,
        MacroAction.READ_TARGET,
        MacroAction.LOOK_AT,
        MacroAction.EXAMINE,
        MacroAction.READ,
        MacroAction.OPEN,
        MacroAction.CLOSE,
        MacroAction.ACTIVATE,
        MacroAction.DEACTIVATE,
        MacroAction.CONNECT,
        MacroAction.DISCONNECT,
        MacroAction.MOVE,
        MacroAction.TAKE,
        MacroAction.PUT,
        MacroAction.POUR,
        MacroAction.MIX,
        MacroAction.DROP,
        MacroAction.SELECT,
        MacroAction.WAIT,
    ),
)

DMPO_SCIWORLD_PHASE_SCHEMA = _schema(
    "dmpo-scienceworld-phase",
    (
        MacroAction.SW_EXPLORE,
        MacroAction.SW_TARGET,
        MacroAction.SW_COLLECT,
        MacroAction.SW_OPERATE,
        MacroAction.SW_PLACE,
    ),
)

DMPO_ALFWORLD_SCHEMA = _schema(
    "dmpo-alfworld",
    (
        MacroAction.GO_TO,
        MacroAction.TAKE,
        MacroAction.PUT,
        MacroAction.OPEN,
        MacroAction.CLOSE,
        MacroAction.TOGGLE,
        MacroAction.CLEAN,
        MacroAction.HEAT,
        MacroAction.COOL,
        MacroAction.USE,
        MacroAction.EXAMINE,
        MacroAction.LOOK,
        MacroAction.INVENTORY,
        MacroAction.THINK,
    ),
)

DMPO_ALFWORLD_REFINED_SCHEMA = _schema(
    "dmpo-alfworld-refined",
    (
        MacroAction.GO_TO_SEARCH,
        MacroAction.GO_TO_OBJECT,
        MacroAction.GO_TO_TARGET,
        MacroAction.OPEN_CURRENT,
        MacroAction.TAKE_TARGET,
        MacroAction.PUT_TARGET,
        MacroAction.CLEAN_TARGET,
        MacroAction.HEAT_TARGET,
        MacroAction.COOL_TARGET,
        MacroAction.TOGGLE_TARGET,
        MacroAction.CLOSE,
        MacroAction.USE,
        MacroAction.EXAMINE,
        MacroAction.LOOK,
        MacroAction.INVENTORY,
        MacroAction.THINK,
    ),
)

DMPO_ALFWORLD_PHASE_SCHEMA = _schema(
    "dmpo-alfworld-phase",
    (
        MacroAction.AW_SEARCH,
        MacroAction.AW_RETRIEVE,
        MacroAction.AW_TRANSFORM,
        MacroAction.AW_PLACE,
        MacroAction.AW_RECOVER,
    ),
)


_BENCHMARK_SCHEMAS: dict[str, ActionSchema] = {
    "functiongym": USERGYM_SIMPLE_SCHEMA,
    "travelgym": USERGYM_SIMPLE_SCHEMA,
    "taugym": USERGYM_SIMPLE_SCHEMA,
    "searchgym": SEARCH_ONLY_SCHEMA,
    "intentiongym": DIALOGUE_ONLY_SCHEMA,
    "persuadegym": DIALOGUE_ONLY_SCHEMA,
    "telepathygym": DIALOGUE_GUESS_SCHEMA,
    "turtlegym": DIALOGUE_GUESS_SCHEMA,
    "webshop": DMPO_WEBSHOP_SCHEMA,
    "dmpowebshop": DMPO_WEBSHOP_SCHEMA,
    "webshopfine": DMPO_WEBSHOP_FINE_SCHEMA,
    "dmpowebshopfine": DMPO_WEBSHOP_FINE_SCHEMA,
    "scienceworld": DMPO_SCIWORLD_SCHEMA,
    "sciworld": DMPO_SCIWORLD_SCHEMA,
    "dmposcienceworld": DMPO_SCIWORLD_SCHEMA,
    "dmposciworld": DMPO_SCIWORLD_SCHEMA,
    "scienceworldrefined": DMPO_SCIWORLD_REFINED_SCHEMA,
    "sciworldrefined": DMPO_SCIWORLD_REFINED_SCHEMA,
    "dmposcienceworldrefined": DMPO_SCIWORLD_REFINED_SCHEMA,
    "dmposciworldrefined": DMPO_SCIWORLD_REFINED_SCHEMA,
    "scienceworldphase": DMPO_SCIWORLD_PHASE_SCHEMA,
    "sciworldphase": DMPO_SCIWORLD_PHASE_SCHEMA,
    "dmposcienceworldphase": DMPO_SCIWORLD_PHASE_SCHEMA,
    "dmposciworldphase": DMPO_SCIWORLD_PHASE_SCHEMA,
    "alfworld": DMPO_ALFWORLD_SCHEMA,
    "dmpoalfworld": DMPO_ALFWORLD_SCHEMA,
    "alfworldrefined": DMPO_ALFWORLD_REFINED_SCHEMA,
    "dmpoalfworldrefined": DMPO_ALFWORLD_REFINED_SCHEMA,
    "alfworldphase": DMPO_ALFWORLD_PHASE_SCHEMA,
    "dmpoalfworldphase": DMPO_ALFWORLD_PHASE_SCHEMA,
}


def normalize_benchmark_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def benchmark_action_schema(benchmark_name: str) -> ActionSchema:
    normalized = normalize_benchmark_name(benchmark_name)
    if normalized not in _BENCHMARK_SCHEMAS:
        available = ", ".join(sorted(_BENCHMARK_SCHEMAS))
        raise KeyError(
            f"Unknown benchmark '{benchmark_name}'. Known action schemas: {available}"
        )
    return _BENCHMARK_SCHEMAS[normalized]


def benchmark_valid_actions(benchmark_name: str) -> tuple[MacroAction, ...]:
    return benchmark_action_schema(benchmark_name).valid_action_types()
