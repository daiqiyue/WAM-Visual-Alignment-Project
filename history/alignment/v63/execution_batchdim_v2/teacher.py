"""Execution-only repair: preserve target probabilities and supply the existing KL batch axis."""
from v63.teacher import FrozenCSATeacher


def policy_target_shape(probability):
    assert probability.shape == (196,)
    return probability.reshape(1, 196)


class BatchDimTeacher(FrozenCSATeacher):
    def target(self, item, data):
        probability, metadata = super().target(item, data)
        return policy_target_shape(probability), metadata
