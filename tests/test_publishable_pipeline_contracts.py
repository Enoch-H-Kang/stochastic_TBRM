from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tbrm_alignment.action_schema import MacroAction, UNIVERSAL_ACTION_ORDER
from tbrm_alignment.eval_dmpo_benchmark import validate_checkpoint_eval_contract
from tbrm_alignment.paired_eval import validate_paired_eval
from tbrm_alignment.paired_eval import merge_eval_shards
from tbrm_alignment.paired_eval import validate_eval_bundle
from tbrm_alignment.stochastic_tbrm import TrajectoryExample, TurnTransition
from tbrm_alignment.stochastic_tbrm import TrajectoryReplayBuffer
from tbrm_alignment.train_offline_stochastic_tbrm import validate_offline_dataset_contract
from tbrm_alignment.train_offline_stochastic_tbrm import load_offline_trajectories
from tbrm_alignment.train_offline_stochastic_tbrm import validate_replay_audit_contract
from tbrm_alignment.train_offline_stochastic_tbrm import (
    build_behavior_cloning_replay_buffer,
)


def phase_trajectory(label: float = 1.0) -> TrajectoryExample:
    action = MacroAction.SW_EXPLORE
    action_id = UNIVERSAL_ACTION_ORDER.index(action)
    transition = TurnTransition(
        benchmark_name="ScienceWorldPhase",
        episode_id="episode",
        task_id="1_1",
        turn_index=0,
        state_text="state",
        next_state_text="next",
        action_type=action,
        action_id=action_id,
        action_text="Action: look around",
        action_payload_text="look around",
        valid_action_ids=(action_id,),
        next_valid_action_ids=(),
        reward=label,
        done=True,
    )
    return TrajectoryExample(
        benchmark_name="ScienceWorldPhase",
        episode_id="episode",
        task_id="1_1",
        transitions=(transition,),
        trajectory_label=label,
        total_reward=label,
        success=label > 0,
    )


class PublishablePipelineContractTest(unittest.TestCase):
    def test_outcome_balanced_replay_samples_both_classes(self) -> None:
        replay = TrajectoryReplayBuffer(capacity=16)
        for _ in range(9):
            replay.add_trajectory(phase_trajectory(1.0))
        replay.add_trajectory(phase_trajectory(0.0))
        batch = replay.sample_trajectories_by_outcome(8, failure_fraction=0.5)
        self.assertEqual(sum(trajectory.success for trajectory in batch), 4)
        self.assertEqual(sum(not trajectory.success for trajectory in batch), 4)

    def test_merge_eval_shards_builds_contiguous_complete_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shards = []
            for start in (0, 2):
                shard = root / f"shard_{start}"
                shard.mkdir()
                shards.append(shard)
                contract = {
                    "environment_benchmark": "ALFWorld",
                    "action_schema": "dmpo-alfworld-phase",
                    "split": "test",
                    "episode_start": start,
                    "episodes_requested": 2,
                    "episodes_completed": 2,
                    "seed": 42,
                    "generator_model": "Qwen/Qwen3.5-4B",
                    "max_new_tokens": 192,
                    "generation_temperature": 0.0,
                    "top_p": 1.0,
                    "do_sample": False,
                    "environment_valid_action_constraint": False,
                    "environment_command_limit": 8,
                    "action_interface": "alfworld_observation_derived_candidates",
                }
                endpoint = {
                    "id": "Qwen/Qwen3.5-4B",
                    "revision": "revision",
                    "dtype": "bfloat16",
                    "max_model_len": 32768,
                    "batching": {"enabled": True, "max_batch_size": 4},
                    "adapter_sha256": None,
                    "created": start,
                }
                (shard / "summary.json").write_text(
                    json.dumps(
                        {
                            "evaluation_contract": contract,
                            "generator_endpoint": endpoint,
                            "episodes_requested": 2,
                            "episodes_completed": 2,
                            "episode_start": start,
                            "summary": {},
                        }
                    )
                )
                (shard / "episodes.jsonl").write_text(
                    "".join(
                        json.dumps(
                            {
                                "episode_index": index,
                                "task_id": str(index),
                                "split": "test",
                                "reward": float(index % 2),
                                "success": bool(index % 2),
                                "steps": index + 1,
                            }
                        )
                        + "\n"
                        for index in range(start, start + 2)
                    )
                )

            output = root / "merged"
            summary = merge_eval_shards(shards, output)
            self.assertEqual(summary["evaluation_contract"]["episode_start"], 0)
            self.assertEqual(summary["evaluation_contract"]["episodes_requested"], 4)
            self.assertEqual(summary["summary"]["success_rate"], 0.5)
            _, episodes = validate_eval_bundle(output)
            self.assertEqual([record["episode_index"] for record in episodes], [0, 1, 2, 3])

    def test_behavior_cloning_can_exclude_failed_rollouts_only(self) -> None:
        successful = phase_trajectory(1.0)
        failed = phase_trajectory(0.0)
        replay, selected = build_behavior_cloning_replay_buffer(
            [successful, failed],
            capacity=8,
            successful_trajectories_only=True,
        )
        self.assertEqual(selected, [successful])
        self.assertEqual(len(replay), 1)
        self.assertEqual(replay.num_transitions, 1)

    def test_behavior_cloning_success_filter_rejects_all_failed_replay(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one successful"):
            build_behavior_cloning_replay_buffer(
                [phase_trajectory(0.0)],
                capacity=8,
                successful_trajectories_only=True,
            )

    def test_prepared_replay_requires_exact_input_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.jsonl"
            with self.assertRaisesRegex(FileNotFoundError, str(missing)):
                load_offline_trajectories(
                    {"name": "prepared_jsonl", "data_file": str(missing)}
                )

    def test_audited_replay_requires_companion_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            replay = Path(directory) / "replay.jsonl"
            replay.write_text("{}\n")
            with self.assertRaisesRegex(FileNotFoundError, "audit report"):
                validate_replay_audit_contract(
                    {
                        "benchmark_name": "ScienceWorldPhase",
                        "data_file": str(replay),
                        "require_replay_audit": True,
                    }
                )

    def test_training_rejects_single_outcome_when_required(self) -> None:
        with self.assertRaisesRegex(ValueError, "fewer than two"):
            validate_offline_dataset_contract(
                [phase_trajectory()],
                {
                    "benchmark_name": "ScienceWorldPhase",
                    "require_outcome_diversity": True,
                },
            )

    def test_training_rejects_macro_schema_mismatch(self) -> None:
        with self.assertRaisesRegex(ValueError, "dataset.benchmark_name"):
            validate_offline_dataset_contract(
                [phase_trajectory()],
                {"benchmark_name": "ScienceWorld"},
            )

    def test_evaluation_rejects_checkpoint_from_other_abstraction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            (checkpoint / "metadata.json").write_text(
                json.dumps(
                    {
                        "benchmark": "ScienceWorld",
                        "num_actions": len(UNIVERSAL_ACTION_ORDER),
                        "universal_action_order": [
                            action.value for action in UNIVERSAL_ACTION_ORDER
                        ],
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "trained for ScienceWorld"):
                validate_checkpoint_eval_contract(checkpoint, "ScienceWorldPhase")

    def test_evaluation_rejects_phase_checkpoint_without_diverse_replay_audit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            (checkpoint / "metadata.json").write_text(
                json.dumps(
                    {
                        "benchmark": "ScienceWorldPhase",
                        "num_actions": len(UNIVERSAL_ACTION_ORDER),
                        "universal_action_order": [
                            action.value for action in UNIVERSAL_ACTION_ORDER
                        ],
                        "dataset_summary": {
                            "outcome_histogram": {"1": 100},
                            "source_sha256": {"replay.jsonl": "hash"},
                        },
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "outcome-diverse"):
                validate_checkpoint_eval_contract(checkpoint, "ScienceWorldPhase")

    def test_pair_rejects_different_task_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, task_ids in (("tbrm", ["a", "b"]), ("baseline", ["b", "a"])):
                bundle = root / name
                bundle.mkdir()
                contract = {
                    "environment_benchmark": "ScienceWorld",
                    "action_schema": "dmpo-scienceworld-phase",
                    "split": "test",
                    "episode_start": 0,
                    "episodes_requested": 2,
                    "episodes_completed": 2,
                    "seed": 42,
                    "generator_model": "Qwen/Qwen3.5-4B",
                    "max_new_tokens": 192,
                    "generation_temperature": 0.0,
                    "top_p": 1.0,
                    "do_sample": False,
                    "environment_valid_action_constraint": True,
                    "environment_command_limit": 128,
                    "action_interface": "scienceworld_public_environment_commands",
                }
                (bundle / "summary.json").write_text(
                    json.dumps(
                        {
                            "evaluation_contract": contract,
                            "generator_endpoint": {
                                "id": "Qwen/Qwen3.5-4B",
                                "revision": "revision",
                                "dtype": "bfloat16",
                                "max_model_len": 32768,
                                "batching": {"enabled": False, "max_batch_size": 1},
                                "adapter_sha256": (
                                    None if name == "tbrm" else "baseline-adapter-hash"
                                ),
                            },
                            "summary": {},
                        }
                    )
                )
                (bundle / "episodes.jsonl").write_text(
                    "".join(
                        json.dumps(
                            {
                                "task_id": task_id,
                                "split": "test",
                                "reward": 0.0,
                            }
                        )
                        + "\n"
                        for task_id in task_ids
                    )
                )
            with self.assertRaisesRegex(ValueError, "ordered tasks"):
                validate_paired_eval(root / "tbrm", root / "baseline")

    def test_pair_reports_deterministic_reward_margin_and_interval(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, rewards in (("tbrm", [1.0, 0.5]), ("baseline", [0.0, 0.5])):
                bundle = root / name
                bundle.mkdir()
                contract = {
                    "environment_benchmark": "ScienceWorld",
                    "action_schema": "dmpo-scienceworld-phase",
                    "split": "test",
                    "episode_start": 0,
                    "episodes_requested": 2,
                    "episodes_completed": 2,
                    "seed": 42,
                    "generator_model": "Qwen/Qwen3.5-4B",
                    "max_new_tokens": 192,
                    "generation_temperature": 0.0,
                    "top_p": 1.0,
                    "do_sample": False,
                    "environment_valid_action_constraint": True,
                    "environment_command_limit": 128,
                    "action_interface": "scienceworld_public_environment_commands",
                }
                (bundle / "summary.json").write_text(
                    json.dumps(
                        {
                            "evaluation_contract": contract,
                            "generator_endpoint": {
                                "id": "Qwen/Qwen3.5-4B",
                                "revision": "revision",
                                "dtype": "bfloat16",
                                "max_model_len": 32768,
                                "batching": {"enabled": False, "max_batch_size": 1},
                                "adapter_sha256": (
                                    None if name == "tbrm" else "baseline-adapter-hash"
                                ),
                            },
                            "summary": {},
                        }
                    )
                )
                (bundle / "episodes.jsonl").write_text(
                    "".join(
                        json.dumps(
                            {
                                "task_id": task_id,
                                "split": "test",
                                "reward": reward,
                                "success": reward > 0,
                            }
                        )
                        + "\n"
                        for task_id, reward in zip(("a", "b"), rewards, strict=True)
                    )
                )
            report = validate_paired_eval(root / "tbrm", root / "baseline")
            self.assertEqual(report["paired_reward_difference"]["mean"], 0.5)
            self.assertEqual(report["paired_reward_difference"]["wins"], 1)
            self.assertEqual(report["paired_reward_difference"]["ties"], 1)

            baseline_summary_path = root / "baseline" / "summary.json"
            baseline_summary = json.loads(baseline_summary_path.read_text())
            baseline_summary["evaluation_contract"]["environment_command_limit"] = 64
            baseline_summary_path.write_text(json.dumps(baseline_summary))
            with self.assertRaisesRegex(ValueError, "environment_command_limit"):
                validate_paired_eval(root / "tbrm", root / "baseline")


if __name__ == "__main__":
    unittest.main()
