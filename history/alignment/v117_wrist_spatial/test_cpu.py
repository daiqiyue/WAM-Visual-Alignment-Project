"""Qualify view routing and gradients before pressing any wrist-only fit."""
import os
import unittest

import torch

from v33.common import ROOT, now, sha, write
from v114_dino_spatial_relation.objective import camera_time_groups, spatial_affinity_loss

from .objective import wrist_affinity_loss
from .runtime import BASE


class WristLossTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(191)
        self.student = torch.randn(2, 36, 5, generator=rng)
        self.teacher = torch.randn(2, 36, 7, generator=rng)
        self.valid = torch.ones(2, 36, dtype=torch.bool)
        self.external = torch.tensor([i for i in range(36) if i % 6 < 3])

    def test_wrist_mask_matches_copying_wrist_into_both_views(self):
        def replicate(value):
            b, _, c = value.shape
            groups = camera_time_groups(value, 3)
            doubled = groups[:, :, 1:2].expand(b, 2, 2, 9, c)
            return doubled.reshape(b, 2, 2, 3, 3, c).permute(0, 1, 3, 2, 4, 5).reshape(b, 36, c)

        reference = spatial_affinity_loss(replicate(self.student), replicate(self.teacher), self.valid, grid=3)
        torch.testing.assert_close(wrist_affinity_loss(self.student, self.teacher, self.valid, grid=3), reference)

    def test_auxiliary_direct_gradient_is_wrist_only(self):
        target = self.teacher.requires_grad_()
        value = self.student.requires_grad_()
        loss = wrist_affinity_loss(value, target, self.valid, grid=3)
        loss.backward()
        g = camera_time_groups(value.grad, 3)
        self.assertEqual(torch.count_nonzero(g[:, :, 0]).item(), 0)
        self.assertGreater(float(g[:, :, 1].norm()), 0)
        self.assertIsNone(target.grad)

    def test_external_and_invalid_future_values_cannot_change_loss(self):
        self.valid[0, 18:] = False
        expected = wrist_affinity_loss(self.student, self.teacher, self.valid, grid=3)
        self.student[:, self.external] = torch.nan
        self.teacher[:, self.external] = torch.nan
        self.student[0, 18:] = self.teacher[0, 18:] = torch.nan
        self.student.requires_grad_()
        loss = wrist_affinity_loss(self.student, self.teacher, self.valid, grid=3)
        self.assertTrue(torch.equal(loss, expected))
        loss.backward()
        self.assertTrue(torch.isfinite(self.student.grad).all())
        self.assertEqual(float(self.student.grad[0, 18:].norm()), 0)

    def test_bf16_scope_preserves_fp32_affinity_computation(self):
        expected = wrist_affinity_loss(self.student, self.teacher, self.valid, grid=3)
        with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
            observed = wrist_affinity_loss(self.student, self.teacher, self.valid, grid=3)
        self.assertTrue(torch.equal(observed, expected))

    def test_checkpoint_source_resolves_from_repository_root(self):
        from .qualify_gpu import checkpoint_sources

        raw = {'objective.py': sha(BASE / 'objective.py')}
        translated = checkpoint_sources(raw)
        self.assertEqual(list(translated), ['alignment/v117_wrist_spatial/objective.py'])
        self.assertTrue(all(sha(ROOT / path) == value for path, value in translated.items()))


if __name__ == '__main__':
    torch.set_num_threads(2)
    report = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(WristLossTests))
    assert report.wasSuccessful() and report.testsRun == 5
    job = os.environ['SLURM_JOB_ID']
    names = ('objective.py', 'runtime.py', 'test_cpu.py', 'qualify_gpu.py', 'GPU.sbatch', 'CPU.sbatch')
    write(BASE / f'CPU_{job}.json', dict(utc=now(), status='wrist_spatial_scope_verified', CPU_job=job,
          sources={name: sha(BASE/name) for name in names}, tests=report.testsRun, retained_updates=0))
