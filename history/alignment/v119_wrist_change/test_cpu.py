import unittest

import torch
from torch.nn import functional as F

from v114_dino_spatial_relation.objective import camera_time_groups
from v117_wrist_spatial.objective import wrist_affinity_loss

from .objective import patch_weights, unmatched_change, wrist_change_affinity


class ChangeObjectiveTests(unittest.TestCase):
    def test_neighborhood_tolerates_one_patch_translation(self):
        target = torch.eye(9)[None]
        source = target.clone()
        source[:, 4] = target[:, 5]
        assert unmatched_change(source, target, 3)[0, 4] == 0
        source[:, 4] = -target[:, 5]
        assert unmatched_change(source, target, 3)[0, 4] == 1

    def test_padding_cannot_beat_negative_matches(self):
        target = torch.ones(1, 9, 1)
        assert unmatched_change(-target, target, 3).min() == 2

    def test_top_quartile_and_missing_future(self):
        current = torch.eye(16)[None].repeat(2, 1, 1)
        future = current.clone()
        replaced = torch.tensor([3, 4, 8, 14])
        future[0, replaced] *= -1
        weights = patch_weights(torch.stack((current, future), dim=1), torch.tensor([True, False]), 4)
        assert (weights[0, :, replaced] == 4).all()
        assert torch.count_nonzero(weights[0] == 4) == 8
        assert (weights[1] == 1).all()

    def test_teacher_and_external_have_no_direct_gradients(self):
        torch.manual_seed(90)
        student = torch.randn(2, 64, 7, requires_grad=True)
        teacher = torch.randn(2, 64, 5, requires_grad=True)
        valid = torch.ones(2, 64, dtype=torch.bool)
        valid[1, 32:] = False
        with torch.no_grad():
            teacher[1, 32:] = torch.nan
        loss = wrist_change_affinity(student, teacher, valid, grid=4)
        loss.backward()
        gradient = camera_time_groups(student.grad, grid=4)
        assert torch.isfinite(loss) and teacher.grad is None
        assert torch.count_nonzero(gradient[:, :, 0]) == torch.count_nonzero(gradient[1, 1]) == 0
        assert gradient[0, :, 1].flatten(1).norm(dim=-1).min() > 0

    def test_no_valid_future_reduces_to_the_uniform_wrist_loss(self):
        torch.manual_seed(91)
        student = torch.randn(1, 64, 9)
        teacher = F.normalize(torch.randn(1, 64, 5), dim=-1)
        valid = torch.arange(64)[None] < 32
        torch.testing.assert_close(wrist_change_affinity(student, teacher, valid, grid=4),
                                   wrist_affinity_loss(student, teacher, valid, grid=4), rtol=1e-6, atol=1e-6)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
