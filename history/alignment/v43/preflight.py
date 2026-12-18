"""Verify all old development pair hashes and actual physical/camera equality."""
from collections import Counter
import json
import os
import numpy as np
from v33.common import ROOT, now, sha, write
from .probe import BASE, plan


def main():
    identity = plan()
    assert len(identity['pairs']) == 30
    assert Counter(p['category'] for p in identity['pairs']) == {
        'Background Textures': 10, 'Light Conditions': 10, 'Sensor Noise': 10}
    assert Counter(p['task_index'] for p in identity['pairs']) == {i: 3 for i in range(10)}
    for item in identity['pairs']:
        path = ROOT / item['npz']; assert sha(path) == item['sha256']
        with np.load(path, allow_pickle=False) as arrays:
            for first, second in [('clean_states','perturbed_states'), ('proprio','perturbed_proprio'),
                                  ('camera_geometry','perturbed_camera_geometry')]:
                assert np.array_equal(arrays[first], arrays[second])
            assert arrays['clean_rgb'].shape == arrays['perturbed_rgb'].shape == (5, 2, 256, 256, 3)
    write(BASE / 'preflight.json', dict(status='completed', utc=now(), job=os.environ['SLURM_JOB_ID'],
        plan_sha256=identity['identity_sha256'], pairs=30, tasks=10, categories=3, offsets=5, cameras=2,
        paired_physics_proprio_camera_exact=True, new_GPU_computation=0, new_rollouts=0))


if __name__ == '__main__':
    main()
