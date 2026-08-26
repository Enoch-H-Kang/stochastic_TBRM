"""Structured state and executable-command helpers for DMPO text worlds.

These helpers are dependency-free because replay preparation imports them
without starting either simulator. They derive deterministic memory from the
ReAct history and never query or mutate an environment.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re
from typing import Iterable, Sequence

from .action_schema import MacroAction, base_macro_action


_ACTION_RE = re.compile(r"Action:\s*(?P<action>[^\n]+)", re.IGNORECASE)
_ROLE_RE = re.compile(
    r"(?:^|\n\n)(?P<role>USER|ASSISTANT):\n(?P<content>.*?)(?=\n\n(?:USER|ASSISTANT):\n|\Z)",
    re.DOTALL,
)

_RECEPTACLES = (
    "armchair", "bathtub", "bathtubbasin", "bed", "box", "bowl", "cabinet", "cart",
    "coffeemachine", "coffeetable", "countertop", "cup", "desk", "desklamp", "diningtable",
    "dresser", "drawer", "floorlamp", "fridge", "garbagecan",
    "handtowelholder", "laundryhamper", "microwave", "mug", "ottoman", "pan", "plate", "pot", "safe",
    "shelf", "shelves", "sidetable", "sink", "sinkbasin", "sofa",
    "stoveburner", "toaster", "toilet", "toiletpaperhanger", "towelholder",
    "tvstand",
)
_OBJECTS = (
    "alarmclock", "apple", "baseballbat", "book", "bowl", "box", "bread", "butterknife", "candle", "cd",
    "cellphone", "cloth", "creditcard", "cup", "dishsponge", "egg", "fork",
    "glassbottle", "handtowel", "houseplant", "kettle", "keychain", "knife",
    "ladle", "laptop", "lettuce", "mug", "newspaper", "pan", "pen",
    "papertowelroll", "pencil", "peppershaker", "pillow", "plate", "plunger", "pot", "potato",
    "remotecontrol", "saltshaker", "soapbar", "soapbottle", "spatula",
    "spoon", "spraybottle", "statue", "tennisracket", "tissuebox",
    "toiletpaper", "tomato", "towel", "vase", "watch", "wateringcan",
    "winebottle",
)
_OPENABLE_RECEPTACLE_TYPES = {"cabinet", "drawer", "fridge", "microwave", "safe"}
_ENTITY_TYPE_ALIASES = {
    "alarm clock": "alarmclock",
    "baseball bat": "baseballbat",
    "butter knife": "butterknife",
    "cell phone": "cellphone",
    "coffee machine": "coffeemachine",
    "coffee table": "coffeetable",
    "credit card": "creditcard",
    "desk lamp": "desklamp",
    "dining table": "diningtable",
    "dish sponge": "dishsponge",
    "floor lamp": "floorlamp",
    "garbage can": "garbagecan",
    "glass bottle": "glassbottle",
    "hand towel": "handtowel",
    "hand towel holder": "handtowelholder",
    "house plant": "houseplant",
    "key chain": "keychain",
    "laundry hamper": "laundryhamper",
    "paper towel roll": "papertowelroll",
    "pepper shaker": "peppershaker",
    "remote control": "remotecontrol",
    "salt shaker": "saltshaker",
    "side table": "sidetable",
    "sink basin": "sinkbasin",
    "soap bar": "soapbar",
    "soap bottle": "soapbottle",
    "spray bottle": "spraybottle",
    "stove burner": "stoveburner",
    "tennis racket": "tennisracket",
    "tissue box": "tissuebox",
    "toilet paper": "toiletpaper",
    "toilet paper hanger": "toiletpaperhanger",
    "towel holder": "towelholder",
    "tv stand": "tvstand",
    "watering can": "wateringcan",
    "wine bottle": "winebottle",
}
_ENTITY_RE = re.compile(
    r"\b(?P<entity>(?:"
    + "|".join(
        re.escape(item)
        for item in sorted(
            {*_RECEPTACLES, *_OBJECTS, *_ENTITY_TYPE_ALIASES},
            key=len,
            reverse=True,
        )
    )
    + r")(?: sliced| cracked)? \d+)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _AlfMemory:
    task: str
    target_type: str | None
    target_object: str | None
    destination_type: str | None
    destination_object: str | None
    destination_location: str | None
    current_location: str | None
    target_location: str | None
    held_object: str | None
    placed_objects: tuple[str, ...]
    visited: tuple[str, ...]
    opened: tuple[str, ...]
    checked_receptacles: tuple[str, ...]
    target_count: int
    transformations: tuple[str, ...]
    required_transformations: tuple[str, ...]
    visible_entities: tuple[str, ...]
    known_receptacles: tuple[str, ...]


@dataclass(frozen=True)
class AlfWorldFacts:
    """History facts used when relabeling coarse ALFWorld demonstrations."""

    held_objects: tuple[str, ...]
    target_objects: tuple[str, ...]
    required_transformations: tuple[str, ...]
    completed_transformations: tuple[str, ...]
    current_receptacle: str | None
    target_object_locations: tuple[str, ...]
    target_receptacles: tuple[str, ...]
    empty_receptacles: tuple[str, ...]


@dataclass(frozen=True)
class ScienceWorldFacts:
    """History facts used when relabeling coarse ScienceWorld demonstrations."""

    goal_room: str | None
    target_objects: tuple[str, ...]
    target_containers: tuple[str, ...]
    held_objects: tuple[str, ...]


def _entity_matches_any(entity: str, candidates: Iterable[str | None]) -> bool:
    """Match numbered simulator entities by normalized type or full name."""

    normalized = _normalized_entity(entity)
    if not normalized:
        return False
    for candidate in candidates:
        other = _normalized_entity(candidate or "")
        if other and normalized == other:
            return True
    return False


def alfworld_facts(history: Sequence[dict[str, str]]) -> AlfWorldFacts:
    memory = _alf_memory(canonical_dmpo_history(history))
    target_objects = tuple(
        _dedupe(item for item in (memory.target_object, memory.target_type) if item)
    )
    target_locations = tuple(
        _dedupe(item for item in (memory.target_location,) if item)
    )
    target_receptacles = tuple(
        _dedupe(item for item in (memory.destination_object, memory.destination_type) if item)
    )
    return AlfWorldFacts(
        held_objects=(memory.held_object,) if memory.held_object else (),
        target_objects=target_objects,
        required_transformations=memory.required_transformations,
        completed_transformations=memory.transformations,
        current_receptacle=memory.current_location,
        target_object_locations=target_locations,
        target_receptacles=target_receptacles,
        empty_receptacles=target_receptacles,
    )


def scienceworld_facts(history: Sequence[dict[str, str]]) -> ScienceWorldFacts:
    canonical = canonical_dmpo_history(history)
    return _scienceworld_facts_cached(_history_cache_key(canonical))


@lru_cache(maxsize=512)
def _scienceworld_facts_cached(history_key: tuple[tuple[str, str], ...]) -> ScienceWorldFacts:
    history = _history_from_cache_key(history_key)
    task = _task_line(_current_task_text(history))
    task_entities = _science_entities(task)
    rooms = _science_rooms(task)
    held: list[str] = []
    for action in _actions(history):
        lowered = action.lower()
        entities = _science_entities(f"the {action}")
        if lowered.startswith(("pick up ", "take ")) and entities:
            held.append(entities[0])
        elif lowered.startswith(("put ", "drop ")):
            held = []
    containers = [
        item for item in task_entities
        if any(word in item for word in ("container", "box", "cup", "beaker", "jar", "pot"))
    ]
    targets = [item for item in task_entities if item not in containers]
    return ScienceWorldFacts(
        goal_room=rooms[0] if rooms else None,
        target_objects=tuple(targets),
        target_containers=tuple(containers),
        held_objects=tuple(held),
    )


def augment_dmpo_state_text(
    benchmark_name: str,
    state_text: str,
    *,
    features: Iterable[str] = ("memory",),
    history: Sequence[dict[str, str]] | None = None,
) -> str:
    """Insert compact simulator memory immediately before ``[History]``."""

    section_name = _section_name(benchmark_name)
    state_text = _strip_section(state_text, section_name)
    history = list(history) if history is not None else _history_from_state(state_text)
    selected = tuple(str(item).strip().lower() for item in features if str(item).strip())
    lines: list[str] = []
    if _kind(benchmark_name) == "alfworld":
        if not selected or "memory" in selected:
            lines.extend(_render_alf_memory(_alf_memory(history)))
    elif not selected or "memory" in selected:
        lines.extend(_render_science_memory(history))
    if "candidate_actions" in selected:
        lines.extend(_render_candidate_inventory(benchmark_name, history))
    return _insert_before_history(
        state_text,
        f"[{section_name}]\n" + ("\n".join(lines) if lines else "none"),
    )


def candidate_conditioned_dmpo_state_text(
    state_text: str,
    *,
    macro_action: MacroAction,
    action_text: str,
) -> str:
    """Add the concrete action whose Q value is being scored."""

    state_text = _strip_section(state_text, "CandidateAction")
    return _insert_before_history(
        state_text,
        "[CandidateAction]\n"
        f"macro: {macro_action.value}\n"
        f"action: {action_text.strip() or 'none'}",
    )


def available_dmpo_macro_actions(
    benchmark_name: str,
    history: Sequence[dict[str, str]],
    actions: Iterable[MacroAction],
    *,
    include_actions: Iterable[MacroAction] = (),
) -> tuple[MacroAction, ...]:
    """Mask macro actions that have no executable command in this state."""

    forced = set(include_actions)
    available = [
        action
        for action in actions
        if action in forced
        or structured_dmpo_command_candidates(benchmark_name, action, history, limit=1)
    ]
    if available:
        return tuple(available)
    # Never hand an empty categorical mask to the policy on a terse observation.
    for action in actions:
        if base_macro_action(action) in {MacroAction.LOOK, MacroAction.INVENTORY, MacroAction.THINK}:
            return (action,)
    return tuple(actions)


def structured_dmpo_command_candidates(
    benchmark_name: str,
    macro_action: MacroAction,
    history: Sequence[dict[str, str]],
    *,
    limit: int = 8,
) -> tuple[str, ...]:
    """Return target-ranked commands compatible with a macro action."""

    history = canonical_dmpo_history(history)
    candidates = (
        _alf_candidates(macro_action, history)
        if _kind(benchmark_name) == "alfworld"
        else _science_candidates(macro_action, history)
    )
    return tuple(_dedupe(candidates)[: max(1, int(limit))])


def _alf_candidates(
    macro_action: MacroAction,
    history: Sequence[dict[str, str]],
) -> list[str]:
    memory = _alf_memory(history)
    if macro_action == MacroAction.AW_TRANSFORM:
        return _alf_transform_phase_candidates(memory)
    if (
        macro_action == MacroAction.AW_PLACE
        and memory.held_object
        and set(memory.required_transformations) - set(memory.transformations)
    ):
        return []
    if macro_action == MacroAction.AW_PLACE and re.search(
        r"\blook at\b",
        memory.task,
        re.IGNORECASE,
    ):
        return []

    phase_members = {
        MacroAction.AW_SEARCH: (
            MacroAction.OPEN_CURRENT,
            MacroAction.GO_TO_SEARCH,
            MacroAction.LOOK,
            MacroAction.EXAMINE,
            MacroAction.INVENTORY,
            MacroAction.THINK,
        ),
        MacroAction.AW_RETRIEVE: (
            MacroAction.GO_TO_OBJECT,
            MacroAction.OPEN_CURRENT,
            MacroAction.TAKE_TARGET,
        ),
        MacroAction.AW_TRANSFORM: (
            MacroAction.GO_TO_TARGET,
        ),
        MacroAction.AW_PLACE: (
            MacroAction.GO_TO_TARGET,
            MacroAction.OPEN_CURRENT,
            MacroAction.PUT_TARGET,
        ),
        MacroAction.AW_RECOVER: (
            MacroAction.LOOK,
            MacroAction.INVENTORY,
            MacroAction.EXAMINE,
            MacroAction.THINK,
            MacroAction.CLOSE,
        ),
    }
    if macro_action in phase_members:
        candidates = _dedupe(
            command
            for member in phase_members[macro_action]
            for command in _alf_candidates(member, history)
        )
        if macro_action == MacroAction.AW_TRANSFORM:
            memory = _alf_memory(history)
            pending = set(memory.required_transformations) - set(memory.transformations)
            tool_types = {
                "clean": {"sink", "sinkbasin"},
                "heat": {"microwave"},
                "cool": {"fridge"},
                "toggle": {"desklamp", "floorlamp"},
            }
            required_tool_types = {
                item
                for transformation in pending
                for item in tool_types.get(transformation, set())
            }
            candidates.extend(
                f"go to {item}"
                for item in memory.known_receptacles
                if _entity_type(item) in required_tool_types
                and item != memory.current_location
            )
        return _dedupe(candidates)

    base = base_macro_action(macro_action)
    current = memory.current_location
    target = memory.target_object
    destination = memory.destination_object
    held = memory.held_object
    visible = set(memory.visible_entities)

    if macro_action == MacroAction.GO_TO_SEARCH:
        pending = [
            item for item in memory.required_transformations
            if item not in memory.transformations
        ]
        needs_search = (
            (held is None and target is None)
            or (held is not None and pending)
            or (held is not None and not pending and destination is None)
        )
        if not needs_search:
            return []
        unvisited = [
            item
            for item in memory.known_receptacles
            if item not in memory.visited and item != current
        ]
        unvisited.sort(
            key=lambda item: _entity_type(item) in _OPENABLE_RECEPTACLE_TYPES
        )
        # A location visit is not a completed search when its container was
        # never opened. Multi-object tasks often require returning to one of
        # several initially closed drawers after depositing the first object.
        unopened_visited = [
            item
            for item in memory.known_receptacles
            if item in memory.visited
            and item not in memory.checked_receptacles
            and _entity_type(item) in _OPENABLE_RECEPTACLE_TYPES
            and item != current
            and item not in unvisited
        ]
        return [f"go to {item}" for item in (*unvisited, *unopened_visited)]
    if macro_action == MacroAction.GO_TO_OBJECT:
        if (
            memory.target_location
            and memory.target_location != current
            and (held is None or held != target)
        ):
            return [f"go to {memory.target_location}"]
        return []
    if macro_action == MacroAction.GO_TO_TARGET:
        return [f"go to {destination}"] if destination and destination != current else []
    if macro_action == MacroAction.OPEN_CURRENT:
        return (
            [f"open {current}"]
            if current
            and _entity_type(current) in _OPENABLE_RECEPTACLE_TYPES
            and current not in memory.opened
            else []
        )
    if macro_action == MacroAction.TAKE_TARGET:
        if (
            target
            and target != held
            and current
            and (target in visible or current == memory.target_location)
        ):
            return [f"take {target} from {current}"]
        return []
    if macro_action == MacroAction.PUT_TARGET:
        return (
            [f"put {held} in/on {destination}"]
            if held and destination and current == destination
            else []
        )
    if macro_action in {
        MacroAction.CLEAN_TARGET, MacroAction.HEAT_TARGET,
        MacroAction.COOL_TARGET, MacroAction.TOGGLE_TARGET,
    }:
        subject = held or target
        if not subject:
            return []
        tool_types = {
            MacroAction.CLEAN_TARGET: ("sinkbasin", "sink"),
            MacroAction.HEAT_TARGET: ("microwave",),
            MacroAction.COOL_TARGET: ("fridge",),
            MacroAction.TOGGLE_TARGET: ("desklamp", "floorlamp"),
        }[macro_action]
        return [
            f"{base.value} {subject} with {item}"
            for item in memory.known_receptacles
            if _entity_type(item) in tool_types and (item == current or item in visible)
        ]
    if base == MacroAction.GO_TO:
        return [f"go to {item}" for item in memory.known_receptacles if item != current]
    if base == MacroAction.OPEN:
        return [f"open {item}" for item in memory.visible_entities if _is_receptacle(item)]
    if base == MacroAction.CLOSE:
        return [f"close {item}" for item in memory.opened if item in visible or item == current]
    if base in {MacroAction.TAKE, MacroAction.PICK_UP}:
        objects = [item for item in memory.visible_entities if not _is_receptacle(item)]
        return [f"take {item} from {current}" for item in _target_first(objects, memory.target_type)] if current and not held else []
    if base == MacroAction.PUT:
        destinations = [item for item in memory.visible_entities if _is_receptacle(item)]
        return [f"put {held} in/on {item}" for item in _target_first(destinations, memory.destination_type)] if held else []
    if base in {MacroAction.CLEAN, MacroAction.HEAT, MacroAction.COOL, MacroAction.TOGGLE}:
        return _alf_candidates({
            MacroAction.CLEAN: MacroAction.CLEAN_TARGET,
            MacroAction.HEAT: MacroAction.HEAT_TARGET,
            MacroAction.COOL: MacroAction.COOL_TARGET,
            MacroAction.TOGGLE: MacroAction.TOGGLE_TARGET,
        }[base], history)
    if base == MacroAction.LOOK:
        return ["look"]
    if base == MacroAction.INVENTORY:
        return ["inventory"]
    if base == MacroAction.THINK:
        return ["think of a new approach"]
    if base in {MacroAction.EXAMINE, MacroAction.USE}:
        return [f"{base.value} {item}" for item in _target_first(memory.visible_entities, memory.target_type)]
    return []


def _alf_transform_phase_candidates(memory: _AlfMemory) -> list[str]:
    pending = [
        item
        for item in memory.required_transformations
        if item not in memory.transformations
    ]
    if (
        re.search(r"\blook at\b", memory.task, re.IGNORECASE)
        and memory.held_object
        and memory.destination_object
    ):
        lamp_location = memory.destination_location or memory.destination_object
        if memory.current_location != lamp_location:
            return [f"go to {lamp_location}"]
        if "toggle" in pending:
            return [f"use {memory.destination_object}"]
        if not pending:
            return [
                f"look at {memory.held_object} under {memory.destination_object}"
            ]
    if not pending:
        return []
    # Clean/heat/cool commands require possession of the task object. Merely
    # observing a target must not make an impossible transform executable.
    subject = memory.held_object
    tool_types = {
        "clean": ("sinkbasin", "sink"),
        "heat": ("microwave",),
        "cool": ("fridge",),
        "toggle": ("desklamp", "floorlamp"),
    }
    commands: list[str] = []
    visible = set(memory.visible_entities)
    found_required_tool = False
    for transformation in pending:
        tools = [
            item
            for item in memory.known_receptacles
            if _entity_type(item) in tool_types[transformation]
        ]
        found_required_tool = found_required_tool or bool(tools)
        for tool in tools:
            if tool != memory.current_location:
                commands.append(f"go to {tool}")
            if tool == memory.current_location or tool in visible:
                if transformation == "toggle":
                    commands.append(f"use {tool}")
                elif subject:
                    commands.append(
                        f"{transformation} {subject} with {tool}"
                    )
    # If the required tool has not appeared in any observation yet, searching
    # known unvisited receptacles is part of the transform phase.  This keeps
    # look-at-light and appliance tasks executable without querying hidden
    # simulator state or a gold plan.
    if not found_required_tool:
        commands.extend(
            f"go to {item}"
            for item in memory.known_receptacles
            if item not in memory.visited and item != memory.current_location
        )
    return _dedupe(commands)


def _science_candidates(
    macro_action: MacroAction,
    history: Sequence[dict[str, str]],
) -> list[str]:
    base = base_macro_action(macro_action)
    latest = _latest_user(history)
    entities = _science_entities(latest)
    if macro_action in {MacroAction.LOOK_AROUND, MacroAction.SW_EXPLORE} or base == MacroAction.LOOK:
        return ["look around"]
    if base == MacroAction.WAIT:
        return ["wait1"]
    if base == MacroAction.SELECT:
        return ["0"]
    if base == MacroAction.TELEPORT:
        return [f"teleport to {room}" for room in _science_rooms(latest)]
    prefix = {
        MacroAction.OPEN: "open", MacroAction.CLOSE: "close",
        MacroAction.ACTIVATE: "activate", MacroAction.DEACTIVATE: "deactivate",
        MacroAction.CONNECT: "connect", MacroAction.DISCONNECT: "disconnect",
        MacroAction.USE: "use", MacroAction.LOOK_AT: "look at",
        MacroAction.EXAMINE: "examine", MacroAction.READ: "read",
        MacroAction.MOVE: "move", MacroAction.PICK_UP: "pick up",
        MacroAction.TAKE: "take", MacroAction.PUT: "put", MacroAction.POUR: "pour",
        MacroAction.MIX: "mix", MacroAction.FOCUS: "focus on", MacroAction.DROP: "drop",
    }.get(base)
    return [f"{prefix} {entity}" for entity in entities] if prefix else []


def _history_cache_key(
    history: Sequence[dict[str, str]],
) -> tuple[tuple[str, str], ...]:
    return tuple(
        (str(item.get("role", "")), str(item.get("content", "")))
        for item in history
    )


def _history_from_cache_key(
    history_key: tuple[tuple[str, str], ...],
) -> list[dict[str, str]]:
    return [
        {"role": role, "content": content}
        for role, content in history_key
    ]


def _alf_memory(history: Sequence[dict[str, str]]) -> _AlfMemory:
    return _alf_memory_cached(_history_cache_key(history))


@lru_cache(maxsize=512)
def _alf_memory_cached(history_key: tuple[tuple[str, str], ...]) -> _AlfMemory:
    history = _history_from_cache_key(history_key)
    task = _task_line(_current_task_text(history))
    target_type, destination_type = _task_entities(task)
    target_count = 2 if re.search(r"\b(?:two|2)\b", task, re.IGNORECASE) else 1
    required = tuple(
        name for name, pattern in (
            ("clean", r"\bclean\b"), ("heat", r"\b(?:hot|heat)\b"),
            ("cool", r"\b(?:cold|cool)\b"),
            ("toggle", r"\b(?:light|lamp|toggle|desklamp|floorlamp)\b"),
        ) if re.search(pattern, task, re.IGNORECASE)
    )

    current = held = target_object = target_location = destination_object = None
    destination_location = None
    pending_take: str | None = None
    pending_put: str | None = None
    visited: list[str] = []
    opened: list[str] = []
    checked: list[str] = []
    transformations: list[str] = []
    placed: list[str] = []
    observed_targets: list[str] = []
    observed_target_locations: dict[str, str | None] = {}
    known: list[str] = []

    # Walk messages in order so an observed object is associated with the room
    # reached by the preceding action.
    for item in history:
        text = str(item.get("content", ""))
        if item.get("role") == "assistant":
            match = _ACTION_RE.search(text)
            if not match:
                continue
            action = match.group("action").strip().lower()
            entities = _alf_entities(action)
            if action.startswith("go to ") and entities:
                current = entities[-1]
                visited.append(current)
            elif action.startswith("open ") and entities:
                opened.append(entities[-1])
                checked.append(entities[-1])
            elif action.startswith("close ") and entities:
                opened = [value for value in opened if value != entities[-1]]
            elif action.startswith(("take ", "pick up ")) and entities:
                pending_take = entities[0]
            elif action.startswith("put "):
                pending_put = entities[0] if entities else held
            elif action.startswith(("clean ", "heat ", "cool ", "toggle ")):
                transformations.append(action.split(maxsplit=1)[0])
        else:
            if pending_take is not None:
                if _alf_observation_confirms_take(text, pending_take):
                    held = pending_take
                    if target_type and _entity_type(held) == target_type:
                        observed_targets.append(held)
                        observed_target_locations[held] = current
                        target_object, target_location = held, current
                pending_take = None
            lamp_power = _alf_observed_lamp_power(text)
            if lamp_power is True:
                transformations.append("toggle")
            elif lamp_power is False:
                transformations = [
                    item for item in transformations if item != "toggle"
                ]
            if pending_put is not None:
                if not _alf_observation_reports_failure(text):
                    if all(
                        required_item in transformations for required_item in required
                    ):
                        placed.append(pending_put)
                        if target_object == pending_put:
                            target_object = None
                            target_location = None
                    held = None
                pending_put = None
            for entity in _alf_entities(text):
                if _is_receptacle(entity):
                    known.append(entity)
                if (
                    target_type
                    and _entity_type(entity) == target_type
                    and entity not in placed
                ):
                    observed_targets.append(entity)
                    observed_target_locations.setdefault(entity, current)
                    target_object, target_location = target_object or entity, current or target_location
                if destination_type and _entity_type(entity) == destination_type:
                    destination_object = destination_object or entity
                    destination_location = destination_location or current

    visible = _alf_entities(_latest_user(history))
    for entity in visible:
        if _is_receptacle(entity):
            known.append(entity)
        if (
            target_type
            and _entity_type(entity) == target_type
            and entity not in placed
        ):
            observed_targets.append(entity)
            observed_target_locations.setdefault(entity, current)
            target_object, target_location = entity, current or target_location
        if destination_type and _entity_type(entity) == destination_type:
            destination_object = entity
            destination_location = current or destination_location
    remaining_targets = [
        entity
        for entity in _dedupe(observed_targets)
        if entity not in placed and entity != held
    ]
    # Finish the object actually in hand before selecting another observed
    # instance. This matters for both single-target tasks with distractors and
    # multi-target tasks, and keeps phase inference tied to confirmed state.
    if held and target_type and _entity_type(held) == target_type:
        target_object = held
        target_location = current
    elif remaining_targets:
        target_object = remaining_targets[0]
        target_location = observed_target_locations.get(target_object)
    else:
        target_object = None
        target_location = None
    return _AlfMemory(
        task=task, target_type=target_type, target_object=target_object,
        destination_type=destination_type, destination_object=destination_object,
        destination_location=destination_location,
        current_location=current, target_location=target_location, held_object=held,
        placed_objects=tuple(_dedupe(placed)),
        visited=tuple(_dedupe(visited)), opened=tuple(_dedupe(opened)),
        checked_receptacles=tuple(_dedupe(checked)),
        target_count=target_count,
        transformations=tuple(_dedupe(transformations)), required_transformations=required,
        visible_entities=tuple(visible), known_receptacles=tuple(_dedupe(known)),
    )


def _alf_observation_reports_failure(text: str) -> bool:
    """Recognize simulator-reported command failure from the public observation."""

    lowered = re.sub(r"\s+", " ", str(text).lower())
    return any(
        marker in lowered
        for marker in (
            " is closed",
            " are closed",
            "can't ",
            "cannot ",
            "couldn't ",
            "do not have ",
            "don't have ",
            "invalid action",
            "nothing happens",
            "not holding ",
        )
    )


def _alf_observation_confirms_take(text: str, entity: str) -> bool:
    """Confirm possession from the simulator response instead of the attempted action."""

    lowered = re.sub(r"\s+", " ", str(text).lower())
    normalized_entity = re.sub(r"\s+", " ", entity.lower()).strip()
    return normalized_entity in lowered and bool(
        re.search(r"\b(?:pick(?:ed)? up|take|took)\b", lowered)
    )


def _alf_observed_lamp_power(text: str) -> bool | None:
    """Return the lamp power state explicitly reported by an observation."""

    lowered = re.sub(r"\s+", " ", str(text).lower())
    if re.search(r"\b(?:turn|turned|switch|switched) on\b", lowered):
        return True
    if re.search(r"\b(?:turn|turned|switch|switched) off\b", lowered):
        return False
    match = re.search(
        r"\b(?:desk ?lamp|floor ?lamp|desklamp|floorlamp) \d+[^.\n]*?"
        r"(?:is|which is) (on|off)\b",
        lowered,
    )
    if match is None:
        return None
    return match.group(1) == "on"


def _render_alf_memory(memory: _AlfMemory) -> list[str]:
    pending = [item for item in memory.required_transformations if item not in memory.transformations]
    return [
        f"task: {memory.task or 'unknown'}",
        f"target_type: {memory.target_type or 'unknown'}",
        f"target_object: {memory.target_object or 'unknown'}",
        f"target_location: {memory.target_location or 'unknown'}",
        f"destination_type: {memory.destination_type or 'unknown'}",
        f"destination_object: {memory.destination_object or 'unknown'}",
        f"destination_location: {memory.destination_location or 'unknown'}",
        f"current_location: {memory.current_location or 'unknown'}",
        f"held_object: {memory.held_object or 'none'}",
        f"pending_transformations: {', '.join(pending) or 'none'}",
        f"visited: {', '.join(memory.visited) or 'none'}",
        f"opened: {', '.join(memory.opened) or 'none'}",
        f"visible_entities: {', '.join(memory.visible_entities) or 'none'}",
    ]


def _render_science_memory(history: Sequence[dict[str, str]]) -> list[str]:
    latest = _latest_user(history)
    actions = _actions(history)
    return [
        f"latest_entities: {', '.join(_science_entities(latest)) or 'none'}",
        f"rooms: {', '.join(_science_rooms(latest)) or 'none'}",
        f"last_action: {actions[-1] if actions else 'none'}",
    ]


def _render_candidate_inventory(benchmark: str, history: Sequence[dict[str, str]]) -> list[str]:
    values: list[str] = []
    for action in MacroAction:
        commands = structured_dmpo_command_candidates(benchmark, action, history, limit=2)
        if commands:
            values.append(f"candidates.{action.value}: {' | '.join(commands)}")
    return values


def _history_from_state(state_text: str) -> list[dict[str, str]]:
    text = state_text.split("[History]\n", 1)[1] if "[History]\n" in state_text else state_text
    return [
        {"role": match.group("role").lower(), "content": match.group("content").strip()}
        for match in _ROLE_RE.finditer(text)
    ]


def _actions(history: Sequence[dict[str, str]]) -> list[str]:
    result: list[str] = []
    for item in history:
        if item.get("role") == "assistant":
            match = _ACTION_RE.search(str(item.get("content", "")))
            if match:
                result.append(match.group("action").strip())
    return result


def _latest_user(history: Sequence[dict[str, str]]) -> str:
    return next((str(x.get("content", "")) for x in reversed(history) if x.get("role") == "user"), "")


def _alf_entities(text: str) -> list[str]:
    return _dedupe(match.group("entity").lower() for match in _ENTITY_RE.finditer(text))


def _entity_type(entity: str) -> str:
    return _normalized_entity(entity)


def _normalized_entity(entity: str) -> str:
    value = re.sub(r"[^a-z0-9 ]+", " ", str(entity).lower())
    value = re.sub(r"\s+", " ", value).strip()
    value = re.sub(r"\s+\d+$", "", value).strip()
    return _ENTITY_TYPE_ALIASES.get(value, value.replace(" ", ""))


def _is_receptacle(entity: str) -> bool:
    return _entity_type(entity) in _RECEPTACLES


def _task_line(text: str) -> str:
    for pattern in (r"your task is to\s*:?\s*([^\n]+)", r"task:\s*([^\n]+)"):
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


def current_dmpo_task_boundary(history: Sequence[dict[str, str]]) -> int | None:
    """Locate the live task after any in-context demonstration trajectory."""

    for index in range(len(history) - 1, -1, -1):
        item = history[index]
        if item.get("role") != "user":
            continue
        content = str(item.get("content", ""))
        if re.search(r"\byour task is to\b\s*:?\s*\S", content, re.IGNORECASE):
            return index
        if content.lstrip().startswith("WebShop [SEP] Instruction:"):
            return index
    return None


def canonical_dmpo_history(
    history: Sequence[dict[str, str]],
    *,
    recent_messages: int | None = None,
) -> list[dict[str, str]]:
    """Drop ICL examples and optionally retain recent live-task messages."""

    items = [dict(item) for item in history]
    boundary = current_dmpo_task_boundary(items)
    if boundary is None:
        return items
    prefix = (
        items[:2]
        if recent_messages is None and _instruction_ok_prefix(items[:2])
        else []
    )
    live = items[boundary:]
    if recent_messages is not None and len(live) > 1:
        keep_recent = max(0, int(recent_messages))
        live = [live[0], *live[1:][-keep_recent:]] if keep_recent else [live[0]]
    return [*prefix, *live]


def _instruction_ok_prefix(history: Sequence[dict[str, str]]) -> bool:
    return (
        len(history) >= 2
        and history[0].get("role") == "user"
        and history[1].get("role") == "assistant"
        and str(history[1].get("content", "")).strip().lower() == "ok"
    )


def _current_task_text(history: Sequence[dict[str, str]]) -> str:
    boundary = current_dmpo_task_boundary(history)
    if boundary is not None:
        return str(history[boundary].get("content", ""))
    return next(
        (str(item.get("content", "")) for item in reversed(history) if item.get("role") == "user"),
        "",
    )


def _task_entities(task: str) -> tuple[str | None, str | None]:
    lowered = task.lower()
    for alias, canonical in sorted(
        _ENTITY_TYPE_ALIASES.items(), key=lambda item: len(item[0]), reverse=True
    ):
        lowered = re.sub(rf"\b{re.escape(alias)}\b", canonical, lowered)
    targets = [item for item in _OBJECTS if re.search(rf"\b{re.escape(item)}s?\b", lowered)]
    target = max(targets, key=len) if targets else None
    match = re.search(r"\b(?:in|on|into|onto|under)\b(?P<tail>.*)$", lowered)
    tail = match.group("tail") if match else lowered
    destinations = [item for item in _RECEPTACLES if re.search(rf"\b{re.escape(item)}\b", tail)]
    return target, (max(destinations, key=len) if destinations else None)


def _target_first(values: Iterable[str], target_type: str | None) -> list[str]:
    return sorted(_dedupe(values), key=lambda item: (not target_type or _entity_type(item) != target_type, item))


def _science_entities(text: str) -> list[str]:
    values = re.findall(
        r"(?:the|a|an) ([a-z][a-z0-9 _-]{1,40}?)(?=[,.;\n]| is | are | contains |$)",
        text.lower(),
    )
    return _dedupe(re.sub(r"\s+", " ", value).strip() for value in values)


def _science_rooms(text: str) -> list[str]:
    rooms = ("kitchen", "bathroom", "bedroom", "living room", "workshop", "greenhouse", "outside")
    return [room for room in rooms if room in text.lower()]


def _section_name(benchmark: str) -> str:
    return "ALFWorldState" if _kind(benchmark) == "alfworld" else "ScienceWorldState"


def _kind(benchmark: str) -> str:
    return "alfworld" if "alfworld" in re.sub(r"[^a-z]", "", benchmark.lower()) else "scienceworld"


def _strip_section(state_text: str, name: str) -> str:
    return re.sub(
        rf"\n\n\[{re.escape(name)}\]\n.*?(?=\n\n\[[A-Za-z0-9_ -]+\]\n|$)",
        "", state_text, count=1, flags=re.DOTALL,
    )


def _insert_before_history(state_text: str, section: str) -> str:
    marker = "\n\n[History]\n"
    return (
        state_text.replace(marker, f"\n\n{section}{marker}", 1)
        if marker in state_text else f"{state_text}\n\n{section}"
    )


def _dedupe(values: Iterable[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        value = str(value).strip()
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result
