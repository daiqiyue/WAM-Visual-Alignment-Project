"""Test the objective's native routing, mask and numerical contracts."""
import os
import random
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from v6.checkpoint import rng
from v33.common import now, sha, write
from v34.verify_training import same_values

from .objective import camera_time_groups, spatial_affinity_loss
from .rng_isolation import isolated_rng


class AffinityTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(191)
        self.student = torch.randn(2, 36, 5, generator=generator)
        self.teacher = torch.randn(2, 36, 7, generator=generator)
        self.mask = torch.ones(2, 36, dtype=torch.bool)

    def test_native_layout(self):
        tag = torch.arange(36)[None, :, None]
        groups = camera_time_groups(tag, 3)
        expected = [[[time*18 + row*6 + view*3 + col for row in range(3) for col in range(3)]
                     for view in range(2)] for time in range(2)]
        self.assertEqual(groups[0, ..., 0].tolist(), expected)

    def test_reference_off_diagonal(self):
        a, b = (F.normalize(camera_time_groups(value, 3), dim=-1) for value in (self.student, self.teacher))
        scalar_losses = []
        for x, y in zip(a.reshape(-1, 9, 5), b.reshape(-1, 9, 7)):
            for i in range(9):
                for j in range(9):
                    if i != j:
                        scalar_losses.append((x[i].dot(x[j])-y[i].dot(y[j])).square())
        expected = torch.stack(scalar_losses).mean()
        got = spatial_affinity_loss(self.student, self.teacher, self.mask, grid=3)
        torch.testing.assert_close(got, expected)

    def test_orthogonal_permutation_preserves_affinity(self):
        rotated_basis = self.student.flip(-1)
        loss = spatial_affinity_loss(self.student, rotated_basis, self.mask, grid=3)
        self.assertLess(float(loss), 1e-12)

    def test_missing_future_does_not_enter_loss_or_gradient(self):
        self.mask[0, 18:] = False
        student = self.student.clone()
        teacher = self.teacher.clone()
        student[0, 18:] = teacher[0, 18:] = torch.nan
        student.requires_grad_(True)
        teacher.requires_grad_(True)
        action_loss = spatial_affinity_loss(student, teacher, self.mask, grid=3)
        expected = spatial_affinity_loss(self.student, self.teacher, self.mask, grid=3)
        self.assertTrue(torch.equal(expected, action_loss))
        action_loss.backward()
        self.assertTrue(torch.isfinite(student.grad).all())
        self.assertGreater(float(student.grad[0, :18].norm()), 0.)
        self.assertEqual(float(student.grad[0, 18:].norm()), 0.)
        self.assertIsNone(teacher.grad)

    def test_training_autocast_does_not_reduce_affinity_precision(self):
        expected = spatial_affinity_loss(self.student, self.teacher, self.mask, grid=3)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            compared = spatial_affinity_loss(self.student, self.teacher, self.mask, grid=3)
        self.assertTrue(torch.equal(expected, compared))

    def test_partial_group_mask_rejected(self):
        self.mask[0, 30] = False
        with self.assertRaisesRegex(AssertionError, 'Partial validity'):
            spatial_affinity_loss(self.student, self.teacher, self.mask, grid=3)

    def test_teacher_construction_rng_isolated_even_if_load_fails(self):
        before = rng()
        for stop in (False, True):
            try:
                with isolated_rng():
                    random.random()
                    np.random.random()
                    torch.rand(2)
                    self.assertFalse(same_values(before, rng()))
                    if stop:
                        raise RuntimeError('simulated loader failure')
            except RuntimeError as failure:
                self.assertTrue(stop)
                self.assertEqual(str(failure), 'simulated loader failure')
            self.assertTrue(same_values(before, rng()))


if __name__ == '__main__':
    from pathlib import Path

    torch.set_num_threads(2)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(AffinityTests)
    report = unittest.TextTestRunner(verbosity=2).run(suite)
    assert report.wasSuccessful()
    root = Path(__file__).resolve().parent
    job = os.environ['SLURM_JOB_ID']
    write(root / f'CPU_{job}.json', dict(utc=now(), job=job, status='spatial_affinity_objective_CPU_verified',
         tests=report.testsRun, optimizer_updates=0, policy_rollouts=0,
         sources={name: sha(root / name) for name in ('objective.py', 'runtime.py', 'rng_isolation.py', 'test_cpu.py')}))
