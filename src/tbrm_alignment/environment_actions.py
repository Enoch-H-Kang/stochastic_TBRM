"""Public environment-action inventories for constrained agent execution.

The helpers in this module deliberately consume only action strings exposed by
the environment at the current state.  They do not inspect task internals,
gold paths, object identifiers, or simulator state.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .action_schema import MacroAction, benchmark_valid_actions
from .dmpo_adapter import infer_dmpo_macro_action


def public_environment_commands(environment: Any) -> tuple[str, ...] | None:
    """Return public executable commands exposed by an environment wrapper.

    ScienceWorld exposes ``getValidActionObjectCombinations`` on its underlying
    simulator.  DMPO wraps that simulator in an object whose ``env`` attribute
    points at it, so both the wrapper and the simulator itself are accepted.
    ``None`` means that no supported public action API was available; an empty
    tuple means that the API was available but returned no commands.
    """

    providers = [environment]
    wrapped = getattr(environment, "env", None)
    if wrapped is not None and wrapped is not environment:
        providers.append(wrapped)

    methods = (
        "getValidActionObjectCombinations",
        "getValidActionObjectCombinationsWithTemplates",
    )
    found_api = False
    for provider in providers:
        for method_name in methods:
            method = getattr(provider, method_name, None)
            if not callable(method):
                continue
            found_api = True
            try:
                payload = method()
            except Exception:  # noqa: BLE001 - fall through to another public API
                continue
            return _normalize_public_commands(payload)
    return () if found_api else None


def commands_by_macro_action(
    benchmark_name: str,
    commands: Iterable[str],
    *,
    history: list[dict[str, str]] | None = None,
) -> dict[MacroAction, tuple[str, ...]]:
    """Group executable command strings using the benchmark's action schema.

    Commands outside the benchmark schema are ignored.  This is intentional:
    the macro critic cannot score action types absent from its configured head.
    """

    allowed = set(benchmark_valid_actions(benchmark_name))
    grouped: dict[MacroAction, list[str]] = {}
    seen: dict[MacroAction, set[str]] = {}
    for raw_command in commands:
        command = str(raw_command).strip()
        if not command:
            continue
        try:
            macro_action = infer_dmpo_macro_action(
                benchmark_name,
                command,
                history=history,
            )
        except ValueError:
            continue
        if macro_action not in allowed:
            continue
        macro_seen = seen.setdefault(macro_action, set())
        if command in macro_seen:
            continue
        macro_seen.add(command)
        grouped.setdefault(macro_action, []).append(command)
    return {action: tuple(values) for action, values in grouped.items()}


def executable_commands_for_policy(commands: Iterable[str]) -> tuple[str, ...]:
    """Remove simulator-management commands from a public action inventory."""

    excluded = {"reset task", "task"}
    return tuple(
        command
        for command in (str(item).strip() for item in commands)
        if command and command.lower() not in excluded
    )


def _normalize_public_commands(payload: Any) -> tuple[str, ...]:
    if isinstance(payload, Mapping):
        for key in ("validActions", "actions", "commands"):
            if key in payload:
                payload = payload[key]
                break
        else:
            payload = [payload]
    if isinstance(payload, (str, bytes)):
        payload = [payload]
    if not isinstance(payload, Sequence) and not isinstance(payload, Iterable):
        return ()

    commands: list[str] = []
    seen: set[str] = set()
    for item in payload:
        if isinstance(item, Mapping):
            value = next(
                (
                    item[key]
                    for key in ("action", "command", "text")
                    if key in item
                ),
                None,
            )
        else:
            value = item
        if value is None:
            continue
        command = str(value).strip()
        if command and command not in seen:
            seen.add(command)
            commands.append(command)
    return tuple(commands)
