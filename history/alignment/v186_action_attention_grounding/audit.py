"""Score all independently held-out action maps without fitting to the validation set."""

from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import read, slurm_done

from .probe import BASE, checked, labels


def verify(job):
    slurm_done(job)
    plan = checked()
    root = BASE / f'GPU_{job}'
    path = root / 'completed.json'
    completed = read(path)
    assert completed['job'] == job and completed['plan'] == plan['identity_sha256']
    assert completed['policy_weights_unchanged'] and completed['action_and_RNG_bitwise_unchanged']
    assert completed['policy_updates'] == completed['new_rollouts'] == 0
    assert len(completed['SDPA_first_window_error']) == 4 and max(completed['SDPA_first_window_error']) <= .01
    gradients = completed['pilot_gradients']
    assert [r['window'] for r in gradients] == plan['gradients']
    assert all(r['direct_current_wrist_only'] and min(r['video_lora_norm'], r['action_q_lora_norm']) > 0 for r in gradients)
    source = root / 'wrist_attention.npy'
    assert sha(source) == completed['maps_sha256']
    maps = np.load(source, allow_pickle=False)
    rows = read(plan['source'])['rows']['validation']
    assert digest([r['window'] for r in rows]) == completed['val_sha256']
    assert maps.shape == (len(rows), 4, 196) and np.isfinite(maps).all() and (maps >= 0).all()
    assert np.allclose(maps.sum(axis=-1), 1, atol=2e-6, rtol=0)
    xy = (np.asarray([r['centers'] for r in rows])[:, :, 1] + .5) / 256
    distance = np.linalg.norm(xy[:, :, None] - labels.GRID, axis=-1).min(axis=1)
    correct = distance <= 1. / 14
    shifted = np.roll(correct.reshape(len(rows),14,14), tuple(plan['fixed_wrong_offset']), axis=(1,2)).reshape(correct.shape)
    assert np.array_equal(correct.sum(-1), shifted.sum(-1))
    assert np.all(correct.sum(-1) > 0)
    original = (maps * correct[:, None]).sum(axis=-1)
    wrong = (maps * shifted[:, None]).sum(axis=-1)
    uniform = correct.mean(axis=-1)
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        groups[r['window']['episode_index']].append(i)
    stat = lambda values: np.stack([values[idx].mean(axis=0) for idx in groups.values()])
    true_ep, shifted_ep, uniform_ep = map(stat, (original, wrong, uniform))
    diff = (true_ep-shifted_ep).mean(axis=-1)
    sample = np.random.default_rng(186).integers(0,len(groups),size=(5000,len(groups)))
    result = dict(utc=now(), job=job, receipt_sha256=sha(path), validation_windows=len(rows), distinct_episodes=len(groups),
                  total_actual_inference_calls=4*len(rows), conditional_current_wrist_mass=dict(
                      correct_per_step=true_ep.mean(axis=0).tolist(), shifted_per_step=shifted_ep.mean(axis=0).tolist(),
                      uniform=float(uniform_ep.mean()), correct=float(true_ep.mean()), shifted=float(shifted_ep.mean()),
                      paired_episode_95=np.quantile(diff[sample].mean(axis=1),[.025,.975]).tolist()),
                  gradients={name:[min(r[name] for r in gradients),max(r[name] for r in gradients)]
                             for name in ('video_lora_norm','action_q_lora_norm')}, calibration=completed['memory_based_calibration'],
                  current_wrist_direct=True, true_and_foil_are_scoring_only=True, original_clean_only=True,
                  policy_updates=0,new_rollouts=0, rows=[dict(window=r['window'], correct=original[i].tolist(),
                  shifted=wrong[i].tolist(), uniform=float(uniform[i])) for i,r in enumerate(rows)])
    out = BASE / 'verified.json'
    assert not out.exists()
    write(out,result)
    print(result['conditional_current_wrist_mass'],result['gradients'],flush=True)


if __name__ == '__main__':
    verify(sys.argv[1])
