"""Regression tests for ALFWorld critic-state canonicalization.

These tests intentionally use the same instruction/ICL/live-task message shape
that the vendored DMPO ALFWorld wrapper supplies at evaluation time.
"""

from __future__ import annotations

import unittest

from tbrm_alignment.action_schema import benchmark_valid_actions
from tbrm_alignment.action_schema import MacroAction
from tbrm_alignment.dmpo_adapter import _render_state, infer_dmpo_macro_action
from tbrm_alignment.dmpo_state_features import (
    _entity_matches_any,
    alfworld_facts,
    augment_dmpo_state_text,
    canonical_dmpo_history,
    structured_dmpo_command_candidates,
)
from tbrm_alignment.eval_dmpo_benchmark import (
    DMPOEvalConfig,
    StochasticTBRMDMPOAgent,
    _phase_aligned_structured_commands,
)


GENERIC_INSTRUCTION = (
    "Interact with a household to solve a task. "
    "Your output must contain Thought and Action lines."
)
ICL_TASK = (
    "You are in a demo room.\n\n"
    "Your task is to: put an apple in cabinet."
)
LIVE_TASK = (
    "You are in the middle of a room. Looking quickly around you, you see "
    "a toilet 1 and a toiletpaperhanger 1.\n\n"
    "Your task is to: put a toiletpaper in toiletpaperhanger."
)


def alfworld_history() -> list[dict[str, str]]:
    return [
        {"role": "user", "content": GENERIC_INSTRUCTION},
        {"role": "assistant", "content": "OK"},
        {"role": "user", "content": ICL_TASK},
        {
            "role": "assistant",
            "content": "Thought: demo\nAction: go to cabinet 1",
        },
        {"role": "user", "content": "Observation: The cabinet 1 is closed."},
        {"role": "user", "content": LIVE_TASK},
        {
            "role": "assistant",
            "content": "Thought: search\nAction: go to toilet 1",
        },
        {
            "role": "user",
            "content": "Observation: On the toilet 1, you see a toiletpaper 1.",
        },
        {
            "role": "assistant",
            "content": "Thought: retrieve\nAction: take toiletpaper 1 from toilet 1",
        },
        {
            "role": "user",
            "content": "Observation: You pick up the toiletpaper 1 from the toilet 1.",
        },
    ]


class AlfWorldCanonicalStateTest(unittest.TestCase):
    def test_canonical_history_drops_icl_and_keeps_final_live_task(self) -> None:
        canonical = canonical_dmpo_history(alfworld_history())
        contents = "\n".join(str(item["content"]) for item in canonical)

        self.assertIn(GENERIC_INSTRUCTION, contents)
        self.assertIn(LIVE_TASK, contents)
        self.assertNotIn(ICL_TASK, contents)
        self.assertNotIn("go to cabinet 1", contents)

    def test_recent_window_always_preserves_goal_and_latest_messages(self) -> None:
        canonical = canonical_dmpo_history(
            alfworld_history(),
            recent_messages=2,
        )

        self.assertEqual(canonical[0]["content"], LIVE_TASK)
        self.assertEqual(len(canonical), 3)
        self.assertIn("take toiletpaper 1", canonical[-2]["content"])
        self.assertIn("You pick up the toiletpaper 1", canonical[-1]["content"])
        self.assertFalse(any(item["content"] == GENERIC_INSTRUCTION for item in canonical))
        self.assertFalse(any("go to toilet 1" in item["content"] for item in canonical))

    def test_zero_recent_messages_means_goal_only(self) -> None:
        canonical = canonical_dmpo_history(alfworld_history(), recent_messages=0)

        self.assertEqual(canonical, [{"role": "user", "content": LIVE_TASK}])

    def test_phase_candidates_cover_distinct_concrete_steps(self) -> None:
        history = alfworld_history()

        search = structured_dmpo_command_candidates(
            "ALFWorldPhase", MacroAction.AW_SEARCH, history[:6], limit=20
        )
        retrieve = structured_dmpo_command_candidates(
            "ALFWorldPhase", MacroAction.AW_RETRIEVE, history[:8], limit=20
        )
        place = structured_dmpo_command_candidates(
            "ALFWorldPhase", MacroAction.AW_PLACE, history, limit=20
        )

        self.assertTrue(any(command.startswith(("go to ", "open ")) for command in search))
        self.assertTrue(any(command.startswith("take toiletpaper 1") for command in retrieve))
        self.assertTrue(any(command.startswith("go to toiletpaperhanger 1") for command in place))

    def test_entity_matching_does_not_confuse_prefix_types(self) -> None:
        self.assertFalse(_entity_matches_any("toiletpaperhanger 1", ("toilet 1",)))
        self.assertTrue(_entity_matches_any("toilet paper 1", ("toiletpaper",)))

    def test_place_can_navigate_to_destination_before_retrieval(self) -> None:
        candidates = structured_dmpo_command_candidates(
            "ALFWorldPhase",
            MacroAction.AW_PLACE,
            alfworld_history()[:6],
            limit=20,
        )

        self.assertIn("go to toiletpaperhanger 1", candidates)

    def test_transform_can_navigate_and_act_without_synthetic_inventory(self) -> None:
        history = [
            {"role": "user", "content": GENERIC_INSTRUCTION},
            {"role": "assistant", "content": "OK"},
            {
                "role": "user",
                "content": (
                    "You see a dining table 1 and a microwave 1.\n\n"
                    "Your task is to: heat some egg and put it on dining table."
                ),
            },
            {"role": "assistant", "content": "Thought: find it\nAction: go to dining table 1"},
            {"role": "user", "content": "Observation: On the dining table 1, you see an egg 1."},
            {
                "role": "assistant",
                "content": "Thought: take it\nAction: take egg 1 from diningtable 1",
            },
            {"role": "user", "content": "Observation: You pick up egg 1."},
            {"role": "assistant", "content": "Thought: heat it\nAction: go to microwave 1"},
            {"role": "user", "content": "Observation: The microwave 1 is closed."},
        ]

        candidates = structured_dmpo_command_candidates(
            "ALFWorldPhase", MacroAction.AW_TRANSFORM, history, limit=20
        )

        self.assertIn("heat egg 1 with microwave 1", candidates)

    def test_under_relation_and_spaced_entity_aliases_are_parsed(self) -> None:
        history = [
            {
                "role": "user",
                "content": (
                    "You see a side table 1 and a desk lamp 1.\n\n"
                    "Your task is to: look at credit card under the desk lamp."
                ),
            }
        ]
        facts = alfworld_facts(history)

        self.assertIn("creditcard", facts.target_objects)
        self.assertIn("desklamp", facts.target_receptacles)
        self.assertIn("desk lamp 1", facts.target_receptacles)
        self.assertIn("toggle", facts.required_transformations)

    def test_pickupable_pot_is_recognized_as_a_task_target(self) -> None:
        history = [
            {
                "role": "user",
                "content": (
                    "You are in a kitchen. You see a pot 1 and a fridge 1.\n\n"
                    "Your task is to: put a cool pot in fridge."
                ),
            },
            {"role": "assistant", "content": "Thought: search\nAction: go to countertop 1"},
            {"role": "user", "content": "Observation: On the countertop 1, you see a pot 1."},
        ]

        facts = alfworld_facts(history)
        candidates = structured_dmpo_command_candidates(
            "ALFWorldPhase", MacroAction.AW_RETRIEVE, history, limit=20
        )

        self.assertIn("pot", facts.target_objects)
        self.assertIn("pot 1", facts.target_objects)
        self.assertIn("take pot 1", "\n".join(candidates))

    def test_transform_phase_navigates_to_and_uses_required_tool(self) -> None:
        history = [
            {
                "role": "user",
                "content": (
                    "You see a countertop 1 and a fridge 1.\n\n"
                    "Your task is to: put a cool potato in countertop."
                ),
            },
            {"role": "assistant", "content": "Thought: found it\nAction: go to sidetable 1"},
            {"role": "user", "content": "Observation: On the sidetable 1 is a potato 1."},
            {"role": "assistant", "content": "Thought: take it\nAction: take potato 1 from sidetable 1"},
            {"role": "user", "content": "Observation: You pick up the potato 1."},
        ]

        candidates = structured_dmpo_command_candidates(
            "ALFWorldPhase", MacroAction.AW_TRANSFORM, history, limit=20
        )
        self.assertIn("go to fridge 1", candidates)

        at_fridge = [
            *history,
            {"role": "assistant", "content": "Thought: cool it\nAction: go to fridge 1"},
            {"role": "user", "content": "Observation: The fridge 1 is open."},
        ]
        candidates = structured_dmpo_command_candidates(
            "ALFWorldPhase", MacroAction.AW_TRANSFORM, at_fridge, limit=20
        )
        self.assertIn("cool potato 1 with fridge 1", candidates)

    def test_transform_phase_searches_observed_rooms_until_tool_is_found(self) -> None:
        history = [
            {
                "role": "user",
                "content": (
                    "You see a bed 1 and a sidetable 1.\n\n"
                    "Your task is to: look at pillow under the desklamp."
                ),
            },
            {"role": "assistant", "content": "Thought: found it\nAction: go to bed 1"},
            {"role": "user", "content": "Observation: On the bed 1 is a pillow 1."},
            {"role": "assistant", "content": "Thought: take it\nAction: take pillow 1 from bed 1"},
            {"role": "user", "content": "Observation: You pick up the pillow 1."},
        ]

        candidates = structured_dmpo_command_candidates(
            "ALFWorldPhase", MacroAction.AW_TRANSFORM, history, limit=20
        )

        self.assertIn("go to sidetable 1", candidates)

    def test_second_target_waits_until_first_held_target_is_placed(self) -> None:
        history = [
            {
                "role": "user",
                "content": (
                    "You see a shelf 1 and a shelf 2.\n\n"
                    "Your task is to: put two creditcard in sidetable."
                ),
            },
            {"role": "assistant", "content": "Thought: first\nAction: go to shelf 1"},
            {"role": "user", "content": "Observation: On shelf 1 is a creditcard 1."},
            {"role": "assistant", "content": "Thought: take\nAction: take creditcard 1 from shelf 1"},
            {"role": "user", "content": "Observation: You pick up creditcard 1."},
            {"role": "assistant", "content": "Thought: second\nAction: go to shelf 2"},
            {"role": "user", "content": "Observation: On shelf 2 is a creditcard 2."},
        ]

        candidates = structured_dmpo_command_candidates(
            "ALFWorldPhase", MacroAction.AW_RETRIEVE, history, limit=20
        )

        self.assertNotIn("take creditcard 2 from shelf 2", candidates)

    def test_deposited_first_target_is_not_retrieved_again(self) -> None:
        history = [
            {
                "role": "user",
                "content": (
                    "You see a dresser 1, drawer 1, and diningtable 1.\n\n"
                    "Your task is to: put two watch in dresser."
                ),
            },
            {"role": "assistant", "content": "Action: go to drawer 1"},
            {"role": "user", "content": "Observation: drawer 1 is closed."},
            {"role": "assistant", "content": "Action: go to diningtable 1"},
            {"role": "user", "content": "Observation: watch 1 is here."},
            {"role": "assistant", "content": "Action: take watch 1 from diningtable 1"},
            {"role": "user", "content": "Observation: You pick up watch 1."},
            {"role": "assistant", "content": "Action: go to dresser 1"},
            {"role": "user", "content": "Observation: dresser 1 is here."},
            {"role": "assistant", "content": "Action: put watch 1 in/on dresser 1"},
            {"role": "user", "content": "Observation: watch 1 is in dresser 1."},
        ]

        retrieve = structured_dmpo_command_candidates(
            "ALFWorldPhase", MacroAction.AW_RETRIEVE, history, limit=20
        )
        search = structured_dmpo_command_candidates(
            "ALFWorldPhase", MacroAction.AW_SEARCH, history, limit=20
        )
        self.assertNotIn("take watch 1 from dresser 1", retrieve)
        self.assertIn("go to drawer 1", search)

    def test_second_observed_target_survives_first_target_deposit(self) -> None:
        history = [
            {
                "role": "user",
                "content": (
                    "You see a diningtable 1 and dresser 1.\n\n"
                    "Your task is to: put two watch in dresser."
                ),
            },
            {"role": "assistant", "content": "Action: go to diningtable 1"},
            {"role": "user", "content": "Observation: watch 1 and watch 2 are here."},
            {"role": "assistant", "content": "Action: take watch 1 from diningtable 1"},
            {"role": "user", "content": "Observation: You pick up watch 1."},
            {"role": "assistant", "content": "Action: go to dresser 1"},
            {"role": "user", "content": "Observation: dresser 1 is here."},
            {"role": "assistant", "content": "Action: put watch 1 in/on dresser 1"},
            {"role": "user", "content": "Observation: watch 1 is in dresser 1."},
        ]

        candidates = structured_dmpo_command_candidates(
            "ALFWorldPhase", MacroAction.AW_RETRIEVE, history, limit=20
        )

        self.assertIn("go to diningtable 1", candidates)

    def test_closed_destination_is_opened_before_retrying_place(self) -> None:
        history = [
            {
                "role": "user",
                "content": (
                    "You see a sinkbasin 1 and fridge 1.\n\n"
                    "Your task is to: put a clean lettuce in fridge."
                ),
            },
            {"role": "assistant", "content": "Action: go to countertop 1"},
            {"role": "user", "content": "Observation: lettuce 1 is here."},
            {"role": "assistant", "content": "Action: take lettuce 1 from countertop 1"},
            {"role": "user", "content": "Observation: You pick up lettuce 1."},
            {"role": "assistant", "content": "Action: go to sinkbasin 1"},
            {"role": "user", "content": "Observation: sinkbasin 1 is here."},
            {"role": "assistant", "content": "Action: clean lettuce 1 with sinkbasin 1"},
            {"role": "user", "content": "Observation: You clean lettuce 1."},
            {"role": "assistant", "content": "Action: go to fridge 1"},
            {"role": "user", "content": "Observation: The fridge 1 is closed."},
            {"role": "assistant", "content": "Action: put lettuce 1 in/on fridge 1"},
            {"role": "user", "content": "Observation: The fridge 1 is closed."},
        ]

        candidates = structured_dmpo_command_candidates(
            "ALFWorldPhase", MacroAction.AW_PLACE, history, limit=20
        )

        self.assertEqual(candidates[0], "open fridge 1")
        self.assertIn("put lettuce 1 in/on fridge 1", candidates)

        aligned = _phase_aligned_structured_commands(
            "ALFWorldPhase", MacroAction.AW_PLACE, history, limit=20
        )
        self.assertEqual(aligned[0], "open fridge 1")

    def test_look_under_lamp_stays_in_transform_phase(self) -> None:
        history = [
            {
                "role": "user",
                "content": (
                    "You see a garbagecan 1 and desk 1.\n\n"
                    "Your task is to: look at cd under the desklamp."
                ),
            },
            {"role": "assistant", "content": "Action: go to desk 1"},
            {"role": "user", "content": "Observation: On desk 1, you see desklamp 1."},
            {"role": "assistant", "content": "Action: go to garbagecan 1"},
            {"role": "user", "content": "Observation: cd 1 is here."},
            {"role": "assistant", "content": "Action: take cd 1 from garbagecan 1"},
            {"role": "user", "content": "Observation: You pick up cd 1."},
        ]

        navigate = _phase_aligned_structured_commands(
            "ALFWorldPhase", MacroAction.AW_TRANSFORM, history, limit=20
        )
        self.assertEqual(navigate[0], "go to desk 1")

        history.extend([
            {"role": "assistant", "content": "Action: go to desk 1"},
            {"role": "user", "content": "Observation: desklamp 1 is off."},
        ])
        use_lamp = _phase_aligned_structured_commands(
            "ALFWorldPhase", MacroAction.AW_TRANSFORM, history, limit=20
        )
        self.assertEqual(use_lamp[0], "use desklamp 1")

        history.extend([
            {"role": "assistant", "content": "Action: use desklamp 1"},
            {"role": "user", "content": "Observation: You turn on desklamp 1."},
        ])

        place = structured_dmpo_command_candidates(
            "ALFWorldPhase", MacroAction.AW_PLACE, history, limit=20
        )
        transform = _phase_aligned_structured_commands(
            "ALFWorldPhase", MacroAction.AW_TRANSFORM, history, limit=20
        )

        self.assertEqual(place, ())
        self.assertEqual(transform[0], "look at cd 1 under desklamp 1")

    def test_search_does_not_revisit_or_open_non_openable_surfaces(self) -> None:
        history = [
            {
                "role": "user",
                "content": (
                    "You see a sidetable 1 and sidetable 2.\n\n"
                    "Your task is to: put a mug in dresser."
                ),
            },
            {"role": "assistant", "content": "Action: go to sidetable 1"},
            {"role": "user", "content": "Observation: sidetable 1 is empty."},
            {"role": "assistant", "content": "Action: go to sidetable 2"},
            {"role": "user", "content": "Observation: sidetable 2 is empty."},
            {"role": "assistant", "content": "Action: go to sidetable 1"},
            {"role": "user", "content": "Observation: sidetable 1 is empty."},
        ]

        candidates = structured_dmpo_command_candidates(
            "ALFWorldPhase", MacroAction.AW_SEARCH, history, limit=20
        )

        self.assertNotIn("go to sidetable 2", candidates)
        self.assertNotIn("open sidetable 1", candidates)

    def test_search_does_not_revisit_a_checked_then_closed_container(self) -> None:
        history = [
            {
                "role": "user",
                "content": (
                    "You see a drawer 1 and drawer 2.\n\n"
                    "Your task is to: put a mug in dresser."
                ),
            },
            {"role": "assistant", "content": "Action: go to drawer 1"},
            {"role": "user", "content": "Observation: drawer 1 is closed."},
            {"role": "assistant", "content": "Action: open drawer 1"},
            {"role": "user", "content": "Observation: drawer 1 is empty."},
            {"role": "assistant", "content": "Action: close drawer 1"},
            {"role": "user", "content": "Observation: drawer 1 is closed."},
            {"role": "assistant", "content": "Action: go to drawer 2"},
            {"role": "user", "content": "Observation: drawer 2 is closed."},
        ]

        candidates = structured_dmpo_command_candidates(
            "ALFWorldPhase", MacroAction.AW_SEARCH, history, limit=20
        )
        self.assertNotIn("go to drawer 1", candidates)

    def test_search_checks_visible_surfaces_before_costly_closed_storage(self) -> None:
        history = [
            {
                "role": "user",
                "content": (
                    "You see a cabinet 1, cabinet 2, and diningtable 1.\n\n"
                    "Your task is to: put a ladle in countertop."
                ),
            }
        ]

        candidates = structured_dmpo_command_candidates(
            "ALFWorldPhase", MacroAction.AW_SEARCH, history, limit=20
        )

        self.assertLess(
            candidates.index("go to diningtable 1"),
            candidates.index("go to cabinet 1"),
        )

    def test_destination_navigation_before_target_discovery_is_search(self) -> None:
        history = [
            {
                "role": "user",
                "content": (
                    "You see a drawer 1 and a drawer 2.\n\n"
                    "Your task is to: put a clean knife in drawer."
                ),
            }
        ]

        phase = infer_dmpo_macro_action(
            "ALFWorldPhase",
            "go to drawer 2",
            history=history,
        )

        self.assertEqual(phase, MacroAction.AW_SEARCH)

    def test_place_requires_an_observably_held_object(self) -> None:
        history = [
            {
                "role": "user",
                "content": (
                    "You see a coffeemachine 1 and mug 2.\n\n"
                    "Your task is to: put a hot mug in coffeemachine."
                ),
            },
            {"role": "assistant", "content": "Action: go to coffeemachine 1"},
            {"role": "user", "content": "Observation: mug 2 is here."},
        ]

        candidates = structured_dmpo_command_candidates(
            "ALFWorldPhase", MacroAction.AW_PLACE, history, limit=20
        )

        self.assertNotIn("put mug 2 in/on coffeemachine 1", candidates)

    def test_failed_second_take_preserves_confirmed_held_object(self) -> None:
        history = [
            {
                "role": "user",
                "content": (
                    "You see a dresser 1 and cabinet 1.\n\n"
                    "Your task is to: put a spraybottle in cabinet."
                ),
            },
            {"role": "assistant", "content": "Action: go to dresser 1"},
            {"role": "user", "content": "Observation: spraybottle 1 and spraybottle 2 are here."},
            {"role": "assistant", "content": "Action: take spraybottle 2 from dresser 1"},
            {"role": "user", "content": "Observation: You pick up spraybottle 2."},
            {"role": "assistant", "content": "Action: take spraybottle 1 from dresser 1"},
            {"role": "user", "content": "Observation: You are carrying too many objects."},
            {"role": "assistant", "content": "Action: go to cabinet 1"},
            {"role": "user", "content": "Observation: The cabinet 1 is open."},
        ]

        candidates = structured_dmpo_command_candidates(
            "ALFWorldPhase", MacroAction.AW_PLACE, history, limit=20
        )

        self.assertIn("put spraybottle 2 in/on cabinet 1", candidates)
        self.assertNotIn("put spraybottle 1 in/on cabinet 1", candidates)

    def test_held_target_wins_over_visible_distractor_for_lamp_transform(self) -> None:
        history = [
            {
                "role": "user",
                "content": (
                    "You see a sidetable 1 and desk 1.\n\n"
                    "Your task is to: look at a statue under the light of a desklamp."
                ),
            },
            {"role": "assistant", "content": "Action: go to desk 1"},
            {"role": "user", "content": "Observation: desklamp 1 is on desk 1."},
            {"role": "assistant", "content": "Action: go to sidetable 1"},
            {"role": "user", "content": "Observation: statue 3 and statue 4 are here."},
            {"role": "assistant", "content": "Action: take statue 4 from sidetable 1"},
            {"role": "user", "content": "Observation: You pick up statue 4."},
            {"role": "assistant", "content": "Action: take statue 3 from sidetable 1"},
            {"role": "user", "content": "Observation: You are carrying too many objects."},
        ]

        candidates = structured_dmpo_command_candidates(
            "ALFWorldPhase", MacroAction.AW_TRANSFORM, history, limit=20
        )

        self.assertIn("go to desk 1", candidates)

    def test_transform_action_requires_possession_not_visibility(self) -> None:
        history = [
            {
                "role": "user",
                "content": (
                    "You see a microwave 1, coffeemachine 1, and mug 2.\n\n"
                    "Your task is to: put a hot mug in coffeemachine."
                ),
            }
        ]

        candidates = structured_dmpo_command_candidates(
            "ALFWorldPhase", MacroAction.AW_TRANSFORM, history, limit=20
        )

        self.assertNotIn("heat mug 2 with microwave 1", candidates)

    def test_place_is_unavailable_while_a_required_transform_is_pending(self) -> None:
        history = [
            {
                "role": "user",
                "content": (
                    "You see a coffeemachine 1 and mug 2.\n\n"
                    "Your task is to: put a hot mug in coffeemachine."
                ),
            },
            {"role": "assistant", "content": "Action: take mug 2 from coffeemachine 1"},
            {"role": "user", "content": "Observation: You pick up mug 2."},
        ]

        candidates = structured_dmpo_command_candidates(
            "ALFWorldPhase", MacroAction.AW_PLACE, history, limit=20
        )

        self.assertEqual(candidates, ())

    def test_memory_uses_final_task_for_target_and_destination(self) -> None:
        canonical = canonical_dmpo_history(alfworld_history())
        facts = alfworld_facts(canonical)
        rendered = augment_dmpo_state_text(
            "ALFWorldRefined",
            "[Benchmark]\nALFWorldRefined\n\n[History]\nplaceholder",
            history=canonical,
        )

        self.assertIn("toiletpaper", facts.target_objects)
        self.assertIn("toiletpaper 1", facts.target_objects)
        self.assertIn("toiletpaperhanger", facts.target_receptacles)
        self.assertIn("toiletpaperhanger 1", facts.target_receptacles)
        self.assertIn("toilet 1", facts.target_object_locations)
        self.assertIn("task: put a toiletpaper in toiletpaperhanger.", rendered)
        self.assertIn("target_type: toiletpaper", rendered)
        self.assertIn("destination_type: toiletpaperhanger", rendered)

    def test_offline_state_renders_recent_history_but_keeps_full_memory(self) -> None:
        state = _render_state(
            "ALFWorldRefined",
            task_id="live-task",
            turn_index=2,
            valid_actions=benchmark_valid_actions("ALFWorldRefined"),
            history=alfworld_history(),
            state_features=("memory",),
            history_window_messages=2,
        )

        rendered_history = state.split("[History]\n", 1)[1]
        self.assertIn(LIVE_TASK, rendered_history)
        self.assertIn("take toiletpaper 1", rendered_history)
        self.assertIn("You pick up the toiletpaper 1", rendered_history)
        self.assertNotIn(ICL_TASK, rendered_history)
        self.assertNotIn(GENERIC_INSTRUCTION, rendered_history)
        self.assertNotIn("go to toilet 1", rendered_history)
        # Memory is derived from the full canonical live trajectory, not only
        # the rendered recency window.
        self.assertIn("current_location: toilet 1", state)
        self.assertIn("held_object: toiletpaper 1", state)

    def test_online_critic_uses_the_same_canonical_recency_window(self) -> None:
        agent = object.__new__(StochasticTBRMDMPOAgent)
        agent.benchmark_name = "ALFWorldRefined"
        agent.config = DMPOEvalConfig(
            benchmark_name="ALFWorldRefined",
            critic_history_window_messages=2,
        )

        critic_history = agent._critic_history(alfworld_history())

        self.assertEqual(critic_history[0]["content"], LIVE_TASK)
        self.assertEqual(len(critic_history), 3)
        self.assertIn("take toiletpaper 1", critic_history[-2]["content"])
        self.assertNotIn(ICL_TASK, "\n".join(item["content"] for item in critic_history))


if __name__ == "__main__":
    unittest.main()
