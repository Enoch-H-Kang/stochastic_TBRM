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
)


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
    "look_around": MacroAction.LOOK,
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
    "scienceworld": DMPO_SCIWORLD_SCHEMA,
    "sciworld": DMPO_SCIWORLD_SCHEMA,
    "dmposcienceworld": DMPO_SCIWORLD_SCHEMA,
    "dmposciworld": DMPO_SCIWORLD_SCHEMA,
    "alfworld": DMPO_ALFWORLD_SCHEMA,
    "dmpoalfworld": DMPO_ALFWORLD_SCHEMA,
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
