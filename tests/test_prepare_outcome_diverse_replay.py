from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tbrm_alignment.action_schema import MacroAction, UNIVERSAL_ACTION_ORDER
from tbrm_alignment.offline_data import load_trajectory_jsonl, write_trajectory_jsonl
from tbrm_alignment.prepare_outcome_diverse_replay import prepare_replay
from tbrm_alignment.stochastic_tbrm import TrajectoryExample, TurnTransition


def trajectory(
    *,
    task_id: str,
    episode_id: str,
    label: float,
    benchmark: str = "ScienceWorld",
    action: MacroAction = MacroAction.LOOK,
    metadata: dict | None = None,
) -> TrajectoryExample:
    action_id = UNIVERSAL_ACTION_ORDER.index(action)
    transition = TurnTransition(
        benchmark_name=benchmark,
        episode_id=episode_id,
        task_id=task_id,
        turn_index=0,
        state_text="state",
        next_state_text="next",
        action_type=action,
        action_id=action_id,
        action_text="Thought: inspect\nAction: look around",
        action_payload_text="look around",
        valid_action_ids=(action_id,),
        next_valid_action_ids=(),
        reward=label,
        done=True,
        metadata=metadata or {},
    )
    return TrajectoryExample(
        benchmark_name=benchmark,
        episode_id=episode_id,
        task_id=task_id,
        transitions=(transition,),
        trajectory_label=label,
        total_reward=label,
        success=label >= 1.0,
    )


class OutcomeReplayTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.dmpo = self.root / "DMPO"
        sci = self.dmpo / "eval_agent/data/sciworld"
        sci.mkdir(parents=True)
        (sci / "taskname2id.json").write_text(json.dumps({"task-a": 1}))
        (sci / "train_indices.json").write_text(json.dumps([["task-a", 1], ["task-a", 2]]))
        (sci / "dev_indices.json").write_text(json.dumps([["task-a", 2]]))
        (sci / "test_indices.json").write_text(json.dumps([["task-a", 3]]))

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _bundle(self, *, split: str = "train", benchmark: str = "ScienceWorld") -> Path:
        bundle = self.root / "seed_42"
        bundle.mkdir()
        item = trajectory(
            task_id="1_1",
            episode_id="scienceworld-online-00000",
            label=0.25,
            benchmark=benchmark,
            action=(
                MacroAction.LOOK_AROUND
                if benchmark == "ScienceWorldRefined"
                else MacroAction.LOOK
            ),
            metadata={"source_split": split},
        )
        write_trajectory_jsonl(bundle / "trajectories.jsonl", [item])
        episode = {
            "benchmark": benchmark,
            "split": split,
            "task_id": "1_1",
            "reward": 0.25,
            "success": False,
        }
        (bundle / "episodes.jsonl").write_text(json.dumps(episode) + "\n")
        (bundle / "summary.json").write_text(
            json.dumps(
                {
                    "benchmark": benchmark,
                    "split": split,
                    "episodes_completed": 1,
                    "seed": 42,
                    "policy": {"generator_model": "test"},
                    "generator_endpoint": {
                        "id": "test",
                        "revision": "pinned-revision",
                        "adapter_sha256": None,
                        "dtype": "bfloat16",
                        "max_model_len": 32768,
                        "batching": {"enabled": False, "max_batch_size": 1},
                    },
                }
            )
        )
        return bundle

    def test_filters_dev_overlap_and_preserves_scalar_rollout_reward(self) -> None:
        expert_path = self.root / "expert.jsonl"
        write_trajectory_jsonl(
            expert_path,
            [
                trajectory(task_id="1_1", episode_id="expert-safe", label=1.0),
                trajectory(task_id="1_2", episode_id="expert-dev-overlap", label=1.0),
            ],
        )
        output = self.root / "merged.jsonl"
        report = prepare_replay(
            benchmark="scienceworld",
            expert_path=expert_path,
            rollout_dirs=[self._bundle()],
            dmpo_root=self.dmpo,
            output_path=output,
            report_path=self.root / "report.json",
        )

        merged = load_trajectory_jsonl(output)
        self.assertEqual([item.trajectory_label for item in merged], [1.0, 0.25])
        self.assertEqual(report["expert_input"]["excluded_task_ids"], ["1_2"])
        self.assertEqual(report["expert_input"]["excluded_heldout_or_unknown"], 1)
        self.assertEqual(report["outcomes"]["unique"], 2)
        self.assertEqual(merged[1].transitions[0].reward, 0.25)
        self.assertEqual(
            merged[1].transitions[0].metadata["original_episode_id"],
            "scienceworld-online-00000",
        )

    def test_rejects_bundle_not_marked_train(self) -> None:
        expert_path = self.root / "expert.jsonl"
        write_trajectory_jsonl(
            expert_path,
            [trajectory(task_id="1_1", episode_id="expert-safe", label=1.0)],
        )
        with self.assertRaisesRegex(ValueError, "not marked split=train"):
            prepare_replay(
                benchmark="scienceworld",
                expert_path=expert_path,
                rollout_dirs=[self._bundle(split="test")],
                dmpo_root=self.dmpo,
                output_path=self.root / "merged.jsonl",
                report_path=self.root / "report.json",
            )

    def test_rejects_rollout_action_schema_mismatch(self) -> None:
        expert_path = self.root / "expert.jsonl"
        write_trajectory_jsonl(
            expert_path,
            [trajectory(task_id="1_1", episode_id="expert-safe", label=1.0)],
        )
        with self.assertRaisesRegex(ValueError, "macro-action schema"):
            prepare_replay(
                benchmark="scienceworld",
                expert_path=expert_path,
                rollout_dirs=[self._bundle(benchmark="ScienceWorldRefined")],
                dmpo_root=self.dmpo,
                output_path=self.root / "merged.jsonl",
                report_path=self.root / "report.json",
            )


if __name__ == "__main__":
    unittest.main()
