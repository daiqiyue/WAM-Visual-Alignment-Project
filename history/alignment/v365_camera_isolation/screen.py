"""Screen separate camera encodings with the unchanged native action expert."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from v166_clean_object_motion_readout.probe import slurm_done
from v218_proprio_memory_projection.screen import losses
from v259_gallery_attention import probe as gallery
from v273_wrist_region_action_causality import diagnose as native
from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint
from v325_temporal_background_causality.slots import INDICES
from v33.common import allocation, digest, now, sha, write
from v364_sensor_cross_view import diagnose as sensor
from wrappers.models import CurrentObservation


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
FRACTIONS = (0.25, 0.5, 1.0)
CAMERAS = {'wrist_isolated': ('wrist',), 'both_isolated': ('external', 'wrist'), 'external_control': ('external',)}
RUN_ARMS = ('wrist_isolated', 'both_isolated')
CLEAN_RATIO = 1.03


def duplicate(current, camera):
    image = {'external': current.image, 'wrist': current.wrist_image}[camera]
    return CurrentObservation(image, image, current.proprio, current.instruction)


def mix_memory(joint, separate, cameras, fraction):
    assert len(joint) == 8 and fraction in (0., *FRACTIONS)
    if fraction == 0.:
        return joint
    output = [x.clone() for x in joint]
    for camera in cameras:
        idx = torch.as_tensor(INDICES[f'{camera}_both'].copy(), device=joint[0].device)
        for dest, other in zip(output, separate[camera], strict=True):
            assert dest.shape == other.shape == (1, 784, 2048)
            source = other.index_select(1, idx)
            if fraction != 1.:
                source = torch.lerp(dest.index_select(1, idx).float(), source.float(), fraction).to(dest.dtype)
            dest.index_copy_(1, idx, source)
    return output


@torch.no_grad()
def memory(runtime, current, seed, mode, fraction):
    cameras = CAMERAS[mode]
    if mode == 'both_isolated' and fraction == 1.:
        separate = [native.memory(runtime, duplicate(current, camera), seed) for camera in cameras]
        return mix_memory(separate[0], dict(zip(cameras, separate, strict=True)), cameras, fraction)
    joint = native.memory(runtime, current, seed)
    separate = {camera: native.memory(runtime, duplicate(current, camera), seed) for camera in cameras}
    return mix_memory(joint, separate, cameras, fraction)


def fixture():
    a, b = np.zeros((8, 8, 3), dtype=np.uint8), np.ones((8, 8, 3), dtype=np.uint8)
    proprio = np.zeros(8)
    current, changed = (CurrentObservation(x, b, proprio, 'example') for x in (a, b))
    for x in (current, changed):
        y = duplicate(x, 'wrist')
        assert y.image is y.wrist_image is b and y.proprio is proprio and y.instruction == current.instruction
    joint = torch.zeros(1, 784, 2048, dtype=torch.bfloat16)
    wrist, external = torch.ones_like(joint), torch.full_like(joint, 2.)
    all_memories = {'wrist': [wrist] * 8, 'external': [external] * 8}
    p = [joint] * 8
    assert mix_memory(p, all_memories, CAMERAS['both_isolated'], 0.) is p
    for mode, cameras in CAMERAS.items():
        for fraction in FRACTIONS:
            actual = mix_memory(p, all_memories, cameras, fraction)
            for camera in ('external', 'wrist'):
                idx = INDICES[f'{camera}_both'].copy()
                value = fraction * (1 if camera == 'wrist' else 2) if camera in cameras else 0.
                assert len(idx) == 392 and torch.all(actual[-1][:, idx] == value)
    assert not torch.any(joint) and torch.all(wrist == 1.) and torch.all(external == 2.)


def freeze():
    fixture()
    assert not PLAN.exists()
    proof = sensor.BASE / 'verified.json'
    result = sensor.sensory.read(proof)
    slurm_done(result['job'])
    assert sha(result['source']) == result['sha256'] and result['exact_wrist_observation_pairs'] == 20
    spec = gallery.checked()
    anchor = BASE.parent / 'v184_query_free_wrist_policy/development/verified_shard0.json'
    row = sensor.sensory.read(anchor)['rows'][0]
    assert row['case_id'] == 'clean_t00_i07' and row['suite'] == 'clean'
    assert row['checkpoint_sha256'] == spec['source_checkpoint']['receipt']['sha256']
    obs = sensor.sensory.observation(row)
    assert len(spec['validation_indices']) == 142
    files = (Path(__file__), BASE / 'SCREEN_GPU.sbatch', BASE / 'development.py', BASE / 'DEVELOPMENT_CPU.sbatch',
             BASE / 'DEVELOPMENT_GPU.sbatch', gallery.PLAN, proof, anchor, Path(native.__file__))
    p = dict(utc=now(), checkpoint=row['checkpoint_sha256'], fixture=row, validation=spec['validation_indices'],
             input_hashes=obs['hashes'], modes={k: list(v) for k, v in CAMERAS.items()}, fractions=FRACTIONS,
             no_plus_read_for_calibration=True, optimizer_updates=0, shared_writes=0,
             rule='Largest fraction within 3 percent of native held-clean MAE, both prefix and full action chunk',
             sources={str(f): sha(f) for f in files})
    p['identity_sha256'] = digest(p)
    write(PLAN, p)
    print('Locked original checkpoint, 142 clean windows and fixed fractions', flush=True)


def checked():
    p = sensor.sensory.read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert p['no_plus_read_for_calibration'] and p['optimizer_updates'] == p['shared_writes'] == 0
    assert all(sha(f) == h for f, h in p['sources'].items())
    return p


@torch.no_grad()
def run():
    from v6.data import Windows

    node = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p, spec = checked(), gallery.checked()
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    runtime = native.restored(out, p, spec['source_checkpoint'], spec)
    fingerprint = FrozenCheckpointFingerprint()
    state = fingerprint(runtime.model)
    assert state == spec['source_checkpoint']['fingerprint'] and len(fingerprint.parameters) == 336
    runtime.model.eval().requires_grad_(False)

    row = p['fixture']
    o = sensor.sensory.observation(row)
    assert o['hashes'] == p['input_hashes']
    obs = CurrentObservation(*(o[k] for k in ('external', 'wrist', 'proprio', 'instruction')))
    saved = Path(row['metadata']).with_name('actions.npy')
    assert sha(saved) == row['executed_action_array_sha256']
    old = np.load(saved, allow_pickle=False)[:8].copy()
    old[:, 6] = old[:, 6] < 0.
    seed = row['policy_seed']
    np.testing.assert_array_equal(native.action(runtime, obs, seed, native.memory(runtime, obs, seed)), old)
    different = CurrentObservation(obs.wrist_image, obs.wrist_image, obs.proprio, obs.instruction)
    assert not np.array_equal(different.image, obs.image)
    a, b = [native.memory(runtime, duplicate(x, 'wrist'), seed) for x in (obs, different)]
    identical = all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
    assert identical
    del a, b
    data, rows = Windows('validation'), []
    for index in p['validation']:
        item = data.get(index)
        assert item['split'] == 'validation'
        current, seed = item['current'], 168000 + index
        start = monotonic()
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        joint = native.memory(runtime, current, seed)
        separate = {camera: native.memory(runtime, duplicate(current, camera), seed) for camera in ('external', 'wrist')}
        base_action = native.action(runtime, current, seed, joint)
        results = {}
        for mode, cameras in CAMERAS.items():
            for fraction in FRACTIONS:
                edited = mix_memory(joint, separate, cameras, fraction)
                action = native.action(runtime, current, seed, edited)
                results[f'{mode}:{fraction}'] = dict(loss=losses(runtime, action, item),
                                                       changed=not np.array_equal(action, base_action))
        assert torch.equal(cpu_rng, torch.get_rng_state()) and torch.equal(cuda_rng, torch.cuda.get_rng_state())
        rows.append(dict(index=index, episode=item['episode_index'], key=item['key'],
                         base=losses(runtime, base_action, item), results=results, seconds=monotonic() - start))
        if len(rows) % 20 == 0:
            print('ACTUAL_CLEAN_CAMERA_ISOLATION', len(rows), flush=True)
    assert fingerprint(runtime.model) == state
    write(out / 'completed.json', dict(utc=now(), plan=p['identity_sha256'], node=node['NodeList'],
          original_clean_action_reproduced=True, full_wrist_independent_of_external=identical,
          no_model_updates=True, no_plus_inputs=True, rows=rows))


def audit(job):
    slurm_done(job)
    plan = checked()
    path = BASE / f'GPU_{job}/completed.json'
    raw = sensor.sensory.read(path)
    assert raw['plan'] == plan['identity_sha256'] and raw['original_clean_action_reproduced']
    assert raw['full_wrist_independent_of_external'] and raw['no_model_updates'] and raw['no_plus_inputs']
    rows = raw['rows']
    assert [r['index'] for r in rows] == plan['validation'] and len(rows) == 142
    keys = [f'{mode}:{fraction}' for mode in CAMERAS for fraction in FRACTIONS]
    by_episode = defaultdict(list)
    for r in rows:
        by_episode[r['episode']].append([r['base'], *[r['results'][k]['loss'] for k in keys]])
    values = np.asarray([np.mean(v, axis=0) for v in by_episode.values()])
    assert values.shape == (71, 10, 2) and np.isfinite(values).all()
    scores = values.mean(axis=0)
    eligible = np.all(scores[1:] <= CLEAN_RATIO * scores[0], axis=1)
    table = {}
    for i, key in enumerate(keys):
        table[key] = dict(whole=float(scores[i + 1, 0]), first_four=float(scores[i + 1, 1]),
                          eligible=bool(eligible[i]), changed_windows=sum(r['results'][key]['changed'] for r in rows))
    selected = {}
    for arm in RUN_ARMS:
        passing = [f for f in FRACTIONS if table[f'{arm}:{f}']['eligible'] and table[f'{arm}:{f}']['changed_windows']]
        if passing:
            selected[arm] = max(passing)
    result = dict(utc=now(), plan=plan['identity_sha256'], job=job, source=str(path), source_sha256=sha(path),
                  clean_windows=142, clean_episodes=71, native_score=scores[0].tolist(), variants=table,
                  selected=selected, no_model_updates=True, no_plus_inputs=True)
    target = BASE / 'verified.json'
    assert not target.exists()
    write(target, result)
    print('CLEAN_ISOLATION_SELECTION', selected, table, flush=True)
    return result


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'run', 'audit'))
    parser.add_argument('job', nargs='?')
    args = parser.parse_args()
    if args.stage == 'audit':
        audit(args.job)
    else:
        {'freeze': freeze, 'run': run}[args.stage]()
