"""Check clean action behavior of the fixed external-image correction."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path

import numpy as np
import torch

from v166_clean_object_motion_readout.probe import slurm_done
from v218_proprio_memory_projection.screen import losses
from v273_wrist_region_action_causality import diagnose as native
from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint
from v33.common import allocation, digest, now, sha, write
from v365_camera_isolation import screen as old
from wrappers.models import CurrentObservation

from . import atlas


BASE = atlas.BASE
ATLAS = BASE / 'clean_external_atlas.npz'
PLAN = BASE / 'screen_plan.json'


def train_atlas():
    receipt = atlas.read(BASE / 'verified.json')
    assert receipt['source_train_episodes'] == 308 and receipt['validation_episodes'] == 71
    assert receipt['plus_inputs'] == receipt['optimizer_updates'] == receipt['new_rollouts'] == 0
    assert receipt['plan_sha256'] == sha(atlas.PLAN) and receipt['artifact_sha256'] == sha(ATLAS)
    with np.load(ATLAS, allow_pickle=False) as bank:
        return {text: (low, high, mask) for text, low, high, mask in zip(
            bank['instructions'].tolist(), bank['low'], bank['high'], bank['allowed'], strict=True)}


def modify(current, banks):
    fit = banks.get(current.instruction)
    if fit is None:
        return current, 0
    image, mask = atlas.project(current.image, *fit)
    count = int(np.count_nonzero(mask))
    if not count:
        return current, 0
    return CurrentObservation(image, current.wrist_image, current.proprio, current.instruction), count


def freeze():
    data = train_atlas()
    assert len(data) == 10 and sum(mask.sum() for _, _, mask in data.values()) > 0
    earlier = old.checked()
    validation = old.gallery.checked()
    p = dict(utc=now(), native_checkpoint=earlier['checkpoint'], checkpoint=earlier['checkpoint'],
             validation=validation['validation_indices'], fixture=earlier['fixture'],
             input_hashes=earlier['input_hashes'], maximum_clean_error_ratio=1.03, optimizer_updates=0,
             no_plus_inputs=True, scope='full and first-four clean action MAE; no OOD until measured',
             sources={str(f): sha(f) for f in (Path(__file__), BASE / 'SCREEN_GPU.sbatch', BASE / 'verified.json',
                     Path(atlas.__file__), atlas.PLAN, ATLAS, old.PLAN, old.gallery.PLAN)})
    p['identity_sha256'] = digest(p)
    assert not PLAN.exists()
    write(PLAN, p)


def checked():
    p = atlas.read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert p['no_plus_inputs'] and p['optimizer_updates'] == 0
    assert all(sha(f) == h for f, h in p['sources'].items())
    return p


@torch.no_grad()
def run():
    from v6.data import Windows

    a = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan, spec, bank = checked(), old.gallery.checked(), train_atlas()
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}_screen"
    out.mkdir()
    rt = native.restored(out, plan, spec['source_checkpoint'], spec)
    fingerprint = FrozenCheckpointFingerprint()
    start = fingerprint(rt.model)
    assert start == spec['source_checkpoint']['fingerprint']
    rt.model.eval().requires_grad_(False)
    row = plan['fixture']
    obs = old.sensor.sensory.observation(row)
    assert obs['hashes'] == plan['input_hashes']
    current = CurrentObservation(*(obs[k] for k in ('external', 'wrist', 'proprio', 'instruction')))
    action_path = Path(row['metadata']).with_name('actions.npy')
    assert sha(action_path) == row['executed_action_array_sha256']
    reference = np.load(action_path, allow_pickle=False)[:8].copy()
    reference[:, 6] = reference[:, 6] < 0

    def act(observation, seed):
        return native.action(rt, observation, seed, native.memory(rt, observation, seed))

    np.testing.assert_array_equal(act(current, row['policy_seed']), reference)
    result = []
    data = Windows('validation')
    for index in plan['validation']:
        item = data.get(index)
        current = item['current']
        adjusted, changed = modify(current, bank)
        assert item['split'] == 'validation' and adjusted.wrist_image is current.wrist_image
        assert adjusted.proprio is current.proprio and adjusted.instruction == current.instruction
        seed = 168000 + index
        before_cpu, before_cuda = torch.get_rng_state(), torch.cuda.get_rng_state()
        raw = act(current, seed)
        restored = act(adjusted, seed) if changed else raw
        assert torch.equal(before_cpu, torch.get_rng_state()) and torch.equal(before_cuda, torch.cuda.get_rng_state())
        result.append(dict(index=index, episode=item['episode_index'], task=item['task_index'], changed_pixels=changed,
                           action_changed=not np.array_equal(raw, restored),
                           original=losses(rt, raw, item), corrected=losses(rt, restored, item)))
        if len(result) % 20 == 0:
            print('REAL_CLEAN_STATIC_BACKGROUND', len(result), flush=True)
    assert fingerprint(rt.model) == start
    write(out / 'completed.json', dict(plan=plan['identity_sha256'], node=a['NodeList'],
          archived_exact=True, same_policy_weights=True, no_plus_inputs=True, rows=result))


def audit(job):
    slurm_done(job)
    plan = checked()
    p = BASE / f'GPU_{job}_screen/completed.json'
    raw = atlas.read(p)
    assert raw['plan'] == plan['identity_sha256'] and raw['archived_exact'] and raw['same_policy_weights']
    assert raw['no_plus_inputs'] and [r['index'] for r in raw['rows']] == plan['validation']
    groups = defaultdict(list)
    for r in raw['rows']:
        groups[r['episode']].append((r['original'], r['corrected']))
    matrix = np.array([np.mean(rows, axis=0) for rows in groups.values()])
    assert matrix.shape == (71, 2, 2) and np.isfinite(matrix).all()
    native_mean, changed_mean = matrix.mean(axis=0)
    ratios = changed_mean / native_mean
    metrics = dict(utc=now(), job=job, clean_windows=len(raw['rows']), clean_episodes=len(groups),
                   source=str(p), source_sha256=sha(p), native_mae=native_mean.tolist(),
                   corrected_mae=changed_mean.tolist(), ratios=ratios.tolist(),
                   modified_windows=sum(bool(r['changed_pixels']) for r in raw['rows']),
                   changed_actions=sum(r['action_changed'] for r in raw['rows']),
                   eligible_for_development=bool((ratios <= plan['maximum_clean_error_ratio']).all()))
    assert not (BASE / 'verified_action_screen.json').exists()
    write(BASE / 'verified_action_screen.json', metrics)
    print(metrics, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'run', 'audit'))
    parser.add_argument('job', nargs='?')
    args = parser.parse_args()
    if args.stage == 'audit':
        audit(args.job)
    else:
        {'freeze': freeze, 'run': run}[args.stage]()
