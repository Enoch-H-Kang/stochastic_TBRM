from __future__ import annotations

import unittest
from unittest.mock import patch
from types import SimpleNamespace

from tbrm_alignment.action_schema import MacroAction
from tbrm_alignment.environment_actions import (
    commands_by_macro_action,
    executable_commands_for_policy,
    public_environment_commands,
)
from tbrm_alignment.eval_dmpo_benchmark import (
    DMPOEvalConfig,
    StochasticTBRMDMPOAgent,
    _phase_aligned_structured_commands,
    run_episode,
    _rank_environment_commands,
)
from tbrm_alignment.eval_qwen_dmpo_baseline import (
    DirectQwenDMPOAgent,
    QwenBaselineConfig,
)


class _ScienceSimulator:
    def getValidActionObjectCombinations(self):
        return [
            "look around",
            "pick up thermometer",
            "connect battery anode to wire terminal 1",
            "look around",
        ]


class _DMPOWrapper:
    def __init__(self):
        self.env = _ScienceSimulator()


class _TemplateOnlySimulator:
    def getValidActionObjectCombinationsWithTemplates(self):
        return [
            {"action": "teleport to kitchen", "template_id": 1},
            {"action": "wait1", "template_id": 2},
        ]


class _OneStepEnv:
    def __init__(self, task, **kwargs):
        self.env = _ScienceSimulator()
        self.state = SimpleNamespace(
            history=[{"role": "user", "content": "Observation: a thermometer."}],
            finished=False,
            success=False,
            reward=0.0,
            steps=0,
            terminate_reason=None,
        )

    def reset(self):
        return "", self.state

    def step(self, response):
        self.state.finished = True
        self.state.success = True
        self.state.steps = 1
        self.state.terminate_reason = "success"
        return "", self.state


class _InventoryAwareAgent:
    benchmark_name = "ScienceWorld"

    def __init__(self):
        self.config = SimpleNamespace(environment_valid_action_constraint=True)
        self.commands = None
        self.last_decision = {}

    def start_episode(self, *, task_id=None):
        self.task_id = task_id

    def set_environment_valid_commands(self, commands):
        self.commands = commands

    def __call__(self, history):
        if "pick up thermometer" not in self.commands:
            raise AssertionError("Current public command inventory was not published")
        self.last_decision = {"macro_action": "pick_up"}
        return "Thought: pick it up.\nAction: pick up thermometer"


class EnvironmentActionsTest(unittest.TestCase):
    def test_phase_executor_candidates_match_selected_macro(self):
        history = [
            {
                "role": "user",
                "content": (
                    "You see a cabinet 1 and a sinkbasin 1.\n\n"
                    "Your task is to: put a clean pan in diningtable."
                ),
            }
        ]

        search = _phase_aligned_structured_commands(
            "ALFWorldPhase",
            MacroAction.AW_SEARCH,
            history,
            limit=20,
        )
        recover = _phase_aligned_structured_commands(
            "ALFWorldPhase",
            MacroAction.AW_RECOVER,
            history,
            limit=20,
        )

        self.assertTrue(search)
        self.assertNotIn("look", search)
        self.assertIn("look", recover)

    def test_alfworld_recover_is_only_a_fallback_phase(self):
        history = [
            {
                "role": "user",
                "content": (
                    "You see a microwave 1 and mug 1.\n\n"
                    "Your task is to: put a hot mug in diningtable."
                ),
            },
            {"role": "assistant", "content": "Action: take mug 1 from countertop 1"},
            {"role": "user", "content": "Observation: You pick up mug 1."},
        ]
        agent = object.__new__(StochasticTBRMDMPOAgent)
        agent.benchmark_name = "ALFWorldPhase"
        agent.config = DMPOEvalConfig(
            benchmark_name="ALFWorldPhase",
            alfworld_mask_unavailable_macros=True,
        )

        actions = agent._state_valid_macro_actions(history)

        self.assertIn(MacroAction.AW_TRANSFORM, actions)
        self.assertNotIn(MacroAction.AW_RECOVER, actions)

    def test_rollout_generator_window_preserves_goal_and_full_memory(self):
        history = [
            {
                "role": "user",
                "content": "You see a fridge 1.\n\nYour task is to: put a cool potato in countertop.",
            },
            {"role": "assistant", "content": "Thought: find\nAction: go to sidetable 1"},
            {"role": "user", "content": "Observation: On sidetable 1 is potato 1."},
            {"role": "assistant", "content": "Thought: take\nAction: take potato 1 from sidetable 1"},
            {"role": "user", "content": "Observation: You pick up potato 1."},
            {"role": "assistant", "content": "Thought: move\nAction: go to fridge 1"},
            {"role": "user", "content": "Observation: The fridge 1 is open."},
        ]
        agent = DirectQwenDMPOAgent(
            QwenBaselineConfig(
                benchmark_name="ALFWorldPhase",
                generator_history_window_messages=2,
            )
        )

        class _Response:
            def raise_for_status(self):
                return None

            def json(self):
                return {"choices": [{"message": {"content": "Thought: ok\nAction: look"}}]}

        with patch(
            "tbrm_alignment.eval_qwen_dmpo_baseline.httpx.post",
            return_value=_Response(),
        ) as request:
            agent._generate_text(history)

        messages = request.call_args.kwargs["json"]["messages"]
        rendered = "\n".join(str(item["content"]) for item in messages)
        self.assertIn("Your task is to: put a cool potato", rendered)
        self.assertIn("held_object: potato 1", rendered)
        self.assertIn("go to fridge 1", rendered)
        self.assertNotIn("go to sidetable 1", rendered)
        self.assertIn("Do not use search[...]", rendered)

    def test_alfworld_direct_policy_uses_observation_derived_command_set(self):
        history = [
            {
                "role": "user",
                "content": (
                    "You see a cabinet 1 and a sinkbasin 1.\n\n"
                    "Your task is to: put a clean pan in diningtable."
                ),
            }
        ]
        agent = DirectQwenDMPOAgent(
            QwenBaselineConfig(
                benchmark_name="ALFWorldPhase",
                structured_observation_action_constraint=True,
            )
        )

        commands = agent._policy_valid_commands(history)

        self.assertIn("go to cabinet 1", commands)
        self.assertIn("look", commands)
        self.assertNotIn("search[pan]", commands)

    def test_public_command_shortlist_prefers_goal_and_observation_entities(self):
        history = [
            {"role": "user", "content": "Your task is to test the battery."},
            {"role": "user", "content": "Observation: a battery and red wire are here."},
        ]
        ranked = _rank_environment_commands(
            history,
            (
                "connect agent to air",
                "connect chair to table",
                "connect battery anode to red wire terminal 1",
            ),
            limit=2,
        )
        self.assertEqual(ranked[0], "connect battery anode to red wire terminal 1")

    def test_public_command_shortlist_demotes_recent_actions_below_limit(self):
        history = [
            {"role": "user", "content": "Your task is to find a thermometer."},
            {"role": "assistant", "content": "Action: teleport to kitchen"},
            {"role": "user", "content": "Observation: You are in the kitchen."},
        ]
        ranked = _rank_environment_commands(
            history,
            ("teleport to kitchen", "teleport to workshop"),
            limit=128,
        )
        self.assertEqual(ranked, ("teleport to workshop", "teleport to kitchen"))

    def test_policy_inventory_excludes_simulator_management_commands(self):
        self.assertEqual(
            executable_commands_for_policy(("look around", "task", "reset task")),
            ("look around",),
        )

    def test_reads_public_actions_through_dmpo_wrapper(self):
        self.assertEqual(
            public_environment_commands(_DMPOWrapper()),
            (
                "look around",
                "pick up thermometer",
                "connect battery anode to wire terminal 1",
            ),
        )

    def test_normalizes_template_action_records(self):
        self.assertEqual(
            public_environment_commands(_TemplateOnlySimulator()),
            ("teleport to kitchen", "wait1"),
        )

    def test_returns_none_when_public_action_api_is_absent(self):
        self.assertIsNone(public_environment_commands(object()))

    def test_groups_only_commands_supported_by_the_macro_schema(self):
        grouped = commands_by_macro_action(
            "scienceworld",
            (
                "look around",
                "pick up thermometer",
                "connect battery anode to wire terminal 1",
                "inventory",  # Public ScienceWorld command, but absent from this schema.
                "go to door",  # Likewise absent from the DMPO ScienceWorld schema.
            ),
        )
        self.assertEqual(grouped[MacroAction.LOOK], ("look around",))
        self.assertEqual(grouped[MacroAction.PICK_UP], ("pick up thermometer",))
        self.assertEqual(
            grouped[MacroAction.CONNECT],
            ("connect battery anode to wire terminal 1",),
        )
        self.assertNotIn(MacroAction.INVENTORY, grouped)

    def test_agent_masks_macros_and_emits_an_exact_public_command(self):
        agent = object.__new__(StochasticTBRMDMPOAgent)
        agent.benchmark_name = "ScienceWorld"
        agent.config = DMPOEvalConfig(
            benchmark_name="ScienceWorld",
            environment_valid_action_constraint=True,
            structured_command_selection="first",
        )
        agent.environment_valid_commands = None
        agent.set_environment_valid_commands(
            (
                "look around",
                "connect battery anode to wire terminal 1",
                "inventory",
            )
        )
        history = [{"role": "user", "content": "Observation: a battery and a wire."}]

        self.assertEqual(
            agent._state_valid_macro_actions(history),
            (MacroAction.CONNECT, MacroAction.LOOK),
        )
        response, source, debug = agent._environment_constrained_response(
            MacroAction.CONNECT,
            history,
        )
        self.assertEqual(
            response,
            "Thought: I will execute an available command of the selected type.\n"
            "Action: connect battery anode to wire terminal 1",
        )
        self.assertEqual(source, "environment_valid_actions")
        self.assertEqual(debug["environment_macro_candidate_count"], 1)

    def test_scienceworld_phase_starts_with_public_explore_command(self):
        agent = object.__new__(StochasticTBRMDMPOAgent)
        agent.benchmark_name = "ScienceWorldPhase"
        agent.config = DMPOEvalConfig(
            benchmark_name="ScienceWorldPhase",
            environment_valid_action_constraint=True,
            scienceworld_mask_unavailable_macros=True,
        )
        agent.environment_valid_commands = (
            "teleport to kitchen",
            "focus on orange light bulb",
            "pick up battery",
        )
        task = {
            "role": "user",
            "content": "Your task is to measure the melting point of mercury.",
        }

        icl_history = [
            {"role": "user", "content": "Example task."},
            {"role": "assistant", "content": "Action: look around"},
            {"role": "user", "content": "Observation: example room."},
            task,
        ]
        self.assertEqual(
            agent._state_valid_macro_actions(icl_history),
            (MacroAction.SW_EXPLORE,),
        )

        history = [
            *icl_history,
            {"role": "assistant", "content": "Action: teleport to kitchen"},
            {"role": "user", "content": "Observation: You teleport to the kitchen."},
        ]
        self.assertIn(MacroAction.SW_TARGET, agent._state_valid_macro_actions(history))

    def test_invalid_selector_output_falls_back_to_an_executable_command(self):
        agent = object.__new__(StochasticTBRMDMPOAgent)
        agent.benchmark_name = "ScienceWorld"
        agent.config = DMPOEvalConfig(
            benchmark_name="ScienceWorld",
            environment_valid_action_constraint=True,
            structured_command_selection="generator",
        )
        agent.environment_valid_commands = (
            "teleport to kitchen",
            "teleport to workshop",
        )
        agent._generate_text = lambda *args, **kwargs: "not a listed action"

        response, source, debug = agent._environment_constrained_response(
            MacroAction.TELEPORT,
            [{"role": "user", "content": "Your task is to find a thermometer."}],
        )
        self.assertEqual(source, "environment_valid_actions_fallback")
        self.assertIn("Action: teleport to kitchen", response)
        self.assertEqual(debug["environment_command_choice"], "teleport to kitchen")

    def test_episode_runner_publishes_inventory_before_policy_call(self):
        agent = _InventoryAwareAgent()
        state, decisions, trajectory = run_episode(
            SimpleNamespace(task_id="test-task"),
            agent,
            {"_env_class": _OneStepEnv},
        )
        self.assertTrue(state.success)
        self.assertEqual(decisions, [{"macro_action": "pick_up"}])
        self.assertIsNone(trajectory)


if __name__ == "__main__":
    unittest.main()
