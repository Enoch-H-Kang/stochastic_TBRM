import unittest

import torch

from tbrm_alignment.action_schema import MacroAction, UNIVERSAL_ACTION_ORDER
from tbrm_alignment.stochastic_tbrm import (
    TrajectoryExample,
    TurnTransition,
    backward_trajectory_regression_loss,
)


class _LinearTrajectoryModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.75))

    @property
    def device(self) -> torch.device:
        return self.weight.device

    @staticmethod
    def _features(state_texts):
        return torch.tensor([float(text) for text in state_texts])

    def selected_q_values(self, state_texts, action_ids):
        del action_ids
        return self._features(state_texts).to(self.device) * self.weight

    def selected_xi_values(self, state_texts, action_ids, *, detach_encoder=False):
        del action_ids, detach_encoder
        return self._features(state_texts).to(self.device) * 0.125


def _trajectory() -> TrajectoryExample:
    action = MacroAction.SW_EXPLORE
    action_id = UNIVERSAL_ACTION_ORDER.index(action)
    transitions = tuple(
        TurnTransition(
            benchmark_name="ScienceWorldPhase",
            episode_id="episode",
            task_id="task",
            turn_index=index,
            state_text=str(feature),
            next_state_text=str(feature + 1),
            action_type=action,
            action_id=action_id,
            action_text="look around",
            action_payload_text="look around",
            valid_action_ids=(action_id,),
            next_valid_action_ids=(action_id,),
            reward=0.0,
            done=index == 4,
        )
        for index, feature in enumerate((1, 2, 3, 4, 5))
    )
    return TrajectoryExample(
        benchmark_name="ScienceWorldPhase",
        episode_id="episode",
        task_id="task",
        transitions=transitions,
        trajectory_label=0.4,
        total_reward=0.4,
        success=False,
    )


class TrajectoryMicrobatchingTest(unittest.TestCase):
    def _loss_and_gradient(self, micro_batch_size: int, eval_batch_size: int):
        model = _LinearTrajectoryModel()
        loss = backward_trajectory_regression_loss(
            model,
            _trajectory(),
            gamma=0.8,
            scale=0.25,
            micro_batch_size=micro_batch_size,
            eval_batch_size=eval_batch_size,
        )
        return loss, float(model.weight.grad)

    def test_microbatching_preserves_loss_and_gradient(self):
        serial = self._loss_and_gradient(1, 1)
        batched = self._loss_and_gradient(3, 4)
        self.assertAlmostEqual(serial[0], batched[0], places=6)
        self.assertAlmostEqual(serial[1], batched[1], places=5)


if __name__ == "__main__":
    unittest.main()
