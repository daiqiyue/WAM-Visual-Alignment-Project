"""Apply the filter before the existing rollout transport records and sends actions."""

from v110_key_selected_evaluation.policy import Policy as NativePolicy

from .filter import CHUNK, filter_chunk


class Policy(NativePolicy):
    previous_gripper = None

    def reset(self):
        self.previous_gripper = None
        return {**super().reset(), "gripper_filter_history_cleared": True}

    def action(self, current, seed):
        actions = super().action(current, seed)
        assert actions.shape == (CHUNK, 7)
        filtered = filter_chunk(actions, self.previous_gripper)
        self.previous_gripper = filtered[-1, 6]
        return filtered
