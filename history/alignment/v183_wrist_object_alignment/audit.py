"""Verify the wrist alignment gradient and serialized frozen readout."""

import sys

import numpy as np

from v33.common import now, sha, write
from v166_clean_object_motion_readout.probe import read, slurm_done

from .qualify import BASE, checked


def verify(job):
    slurm_done(job)
    plan = checked()
    folder = BASE / f'GPU_{job}'
    path = folder / 'completed.json'
    proof = read(path)
    readout = folder / 'wrist_readout.npz'
    assert proof['job'] == job and proof['plan'] == plan['identity_sha256']
    assert sha(readout) == proof['readout_sha256'] and proof['heldout_windows'] == 233
    assert proof['heldout_max_abs_reproduction_error'] <= 1e-10
    cases = proof['gradients']
    assert proof['weights_unchanged'] and proof['policy_updates'] == proof['new_rollouts'] == 0
    assert [r['window'] for r in cases] == plan['gradient_windows']
    assert all(r['current_wrist_direct'] and r['video_lora_norm'] > 0 and r['action_to_aux_ratio'] > 0 for r in cases)
    assert proof['calibration'] == .15 * np.median([r['action_to_aux_ratio'] for r in cases])
    shapes = {'prior': ((14,), (14,), (196,), (14, 196)), 'residual': ((192,), (192,), (1,), (192, 1))}
    with np.load(readout, allow_pickle=False) as weights:
        expected = {f'{r["window"]["task_index"]}_{name}_{i}': shape for r in cases for name, shape_list in shapes.items()
                    for i, shape in enumerate(shape_list)}
        assert set(weights.files) == set(expected)
        assert all(weights[k].shape == shape and np.isfinite(weights[k]).all() for k, shape in expected.items())
    norms = [r['video_lora_norm'] for r in cases]
    dest = BASE / 'verified.json'
    assert not dest.exists()
    write(dest, dict(utc=now(), job=job, qualification_sha256=sha(path), frozen_readout_sha256=sha(readout),
                     val_reproduced=proof['heldout_windows'], heldout_max_abs_error=proof['heldout_max_abs_reproduction_error'],
                     direct_wrist_only=True, video_lora_norm_range=[min(norms), max(norms)],
                     calibration=proof['calibration'], policy_updates=0, new_rollouts=0))


if __name__ == '__main__':
    verify(sys.argv[1])
