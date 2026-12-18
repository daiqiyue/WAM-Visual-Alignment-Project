"""Measure a frozen paired-controller grasp handoff on original clean episodes."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path

import numpy as np

from v33.common import ROOT as WORKSPACE
from v33.common import allocation, digest, sha, write
from v124_future_noise_medoid.consensus import normalized_actions
from v166_clean_object_motion_readout.probe import slurm_done
from v326_native_wrist_checkpoint_mix import mix
from v363_shared_noise_flow.coupled import Coupled, physical


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
SPLIT = WORKSPACE / 'dataset_split_v3.json'
ARMS = ('anchor', 'donor', 'gripper_only', 'translation_and_gripper')
ACTION_ROOT = WORKSPACE / 'phase1/assets'


def first_close_index(closed, span, start, stop):
    return next((i for i in range(start, stop) if closed[i:i + span].all() and len(closed[i:i + span]) == span), None)


def handoff(anchor, donor):
    assert anchor.shape == donor.shape == (8, 7)
    a, b = anchor[:, 6] < 0.5, donor[:, 6] < 0.5
    close = first_close_index(b, 3, 1, 4)
    use_donor = not a.any() and not b[0] and close is not None
    partial, joint = anchor.copy(), anchor.copy()
    if use_donor:
        partial[:, 6] = donor[:, 6]
        joint[:, [0, 1, 2, 6]] = donor[:, [0, 1, 2, 6]]
    return use_donor, partial, joint


def fixture():
    anchor = np.zeros((8, 7))
    anchor[:, 6] = 1.0
    donor = anchor + 0.1
    donor[:, 6] = 1.0
    assert not handoff(anchor, donor)[0]
    donor[2:5, 6] = 0
    take, partial, joint = handoff(anchor, donor)
    assert take
    np.testing.assert_array_equal(partial[:, :6], anchor[:, :6])
    np.testing.assert_array_equal(joint[:, 3:6], anchor[:, 3:6])
    np.testing.assert_array_equal(joint[:, :3], donor[:, :3])
    np.testing.assert_array_equal(partial[:, 6], donor[:, 6])
    np.testing.assert_array_equal(joint[:, 6], donor[:, 6])


def freeze():
    import pandas as pd
    from v6.data import Windows

    fixture()
    p = mix.checked()
    assert p['original_clean_only'] and p['no_plus_inputs']
    data = Windows('validation')
    assert len(data.episodes) == 71 and len(p['validation']) == 142
    sources = {str(path): sha(path) for path in (SPLIT, mix.PLAN, Path(__file__), ROOT / 'GPU.sbatch')}
    roster = {tuple(q[k] for k in ('episode_index', 'frame')): {**q, 'regular': True, 'event': False}
              for i in p['validation'] for q in (data.spec(i),)}
    for item in data.episodes:
        ep = item['episode_index']
        source = ACTION_ROOT / data.manifest['repo_id'] / 'data/chunk-000' / f'episode_{ep:06d}.parquet'
        sources[str(source)] = sha(source)
        a = np.stack(pd.read_parquet(source, columns=['action'])['action'])
        assert a.shape == (item['length'], 7) and np.isfinite(a).all()
        closed = a[:, 6] < .5
        close = next((i for i in range(3, len(a) - 5)
                      if not closed[i - 3:i].any() and closed[i:i + 3].all()), None)
        if close is not None:
            frame = close - 2
            q = roster.setdefault((ep, frame), dict(episode_index=ep, frame=frame, task_index=item['task_index'],
                                                     split='validation', regular=False))
            q.update(event=True, expert_close_offset=2)
    rows = [roster[key] for key in sorted(roster)]
    assert all(q['split'] == 'validation' for q in rows)
    lock = dict(sources=sources, endpoint_source=p['identity_sha256'], roster=rows, new_updates=0, plus_inputs=0,
                rule='anchor all open; donor begins open and has three consecutive closes within 1–3',
                measurement='first four executed actions; gripper errors and normalized translation/rotation MAE')
    lock['identity_sha256'] = digest(lock)
    assert not PLAN.exists()
    write(PLAN, lock)
    print('FROZEN_GRASP_LOCKED', len(rows), sum(q['event'] for q in rows), lock['identity_sha256'], flush=True)


def checked():
    p = mix.read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(Path(path)) == value for path, value in p['sources'].items())
    return p


def run():
    import torch
    from v6.data import Windows
    from v259_gallery_attention import probe
    from wrappers.models import CurrentObservation

    allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    assert 'H100' in torch.cuda.get_device_name().upper()
    lock, source = checked(), mix.checked()
    assert lock['endpoint_source'] == source['identity_sha256']
    out = ROOT / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    point = source['native']
    runtime = mix.native.restored(out, {'checkpoint': point['receipt']['sha256']}, point, probe.checked())
    stack = Coupled(runtime, source)
    training_stats = runtime.adapter.stats
    clips = Windows('validation')
    rows = []
    with torch.no_grad():
        for key, weight in (('anchor', 0.0), ('donor', 1.0)):
            ref = source['fixture'][key]
            assert sha(ref['obs']) == ref['obs_sha256'] and sha(ref['actions']) == ref['action_sha256']
            with np.load(ref['obs'], allow_pickle=False) as z:
                obs = CurrentObservation(z['image'], z['wrist_image'], z['proprio'], str(z['instruction'].item()))
            expected = np.load(ref['actions'], allow_pickle=False)[:8].copy()
            expected[:, 6] = expected[:, 6] < 0
            np.testing.assert_array_equal(expected, stack.action(obs, ref['seed'], weight))
        for spec in lock['roster']:
            item = clips.at(spec)
            ep, frame = spec['episode_index'], spec['frame']
            assert item['episode_index'] == ep and item['current_index'] == frame and item['split'] == 'validation'
            current = item['current']
            noise = 810000 + 2000 * ep + frame
            cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
            context = stack.observations(current, noise)
            a, b = (physical(stack.sample(current, noise, context, w), training_stats) for w in (0.0, 1.0))
            assert torch.equal(cpu, torch.get_rng_state()) and torch.equal(gpu, torch.cuda.get_rng_state())
            take, grip, joint = handoff(a, b)
            predictions = normalized_actions(np.stack([a, b, grip, joint]), training_stats)
            rows.append(dict(spec=spec, seed=noise, changed=take, predictions=predictions.tolist(),
                             target=item['actions'][:, :7].tolist(), mask=item['action_mask'][:, :7].tolist()))
            if len(rows) % 30 == 0:
                print('FROZEN_GRASP_CLEAN_ROWS', len(rows), flush=True)
        assert stack.weights.mode == 'anchor' and stack.weights.fingerprint(runtime.model) == point['fingerprint']
    write(out / 'completed.json', dict(plan=lock['identity_sha256'], endpoints_exact=True, new_updates=0,
                                       plus_inputs=0, action_stats=training_stats, rows=rows))
    print('FROZEN_GRASP_CLEAN_COMPLETE', len(rows), flush=True)


def audit(job):
    slurm_done(job)
    lock = checked()
    source = ROOT / f'GPU_{job}/completed.json'
    packet = mix.read(source)
    assert packet['plan'] == lock['identity_sha256'] and packet['endpoints_exact']
    assert packet['plus_inputs'] == packet['new_updates'] == 0
    assert [r['spec'] for r in packet['rows']] == lock['roster']
    grouped = {group: defaultdict(list) for group in ('regular', 'event', 'triggered')}
    low, high = (packet['action_stats'][k][6] for k in ('min', 'max'))
    masked = packet['action_stats'].get('mask', [True] * 7)[6]
    threshold = (2 * (0.5 - low) / (high - low) - 1) if masked else 0.5
    for row in packet['rows']:
        predicted, target = np.asarray(row['predictions']), np.asarray(row['target'])
        assert predicted.shape == (4, 8, 7) and np.isfinite(predicted).all()
        assert target.shape == (8, 7) and all(all(m) for m in row['mask'][:4])
        a, b, g, j = (predicted[i] for i in range(4))
        a_closed, b_closed = a[:, 6] < threshold, b[:, 6] < threshold
        assert row['changed'] == (not a_closed.any() and not b_closed[0] and first_close_index(b_closed, 3, 1, 4) is not None)
        if row['spec']['event']:
            assert (target[:2, 6] >= threshold).all() and (target[2:5, 6] < threshold).all()
        if row['changed']:
            np.testing.assert_array_equal(a[:, :6], g[:, :6])
            np.testing.assert_array_equal(a[:, 3:6], j[:, 3:6])
            np.testing.assert_array_equal(b[:, 6], g[:, 6])
            np.testing.assert_array_equal(b[:, [0, 1, 2, 6]], j[:, [0, 1, 2, 6]])
        else:
            np.testing.assert_array_equal(a, g)
            np.testing.assert_array_equal(a, j)
        pred, truth = predicted[:, :4], target[:4]
        delta = np.abs(pred - truth)
        stats = np.array([((pred[:, :, 6] < threshold) != (truth[:, 6] < threshold)).sum(1),
                          delta[..., :3].mean((1, 2)), delta[..., 3:6].mean((1, 2))])
        for name in ('regular', 'event'):
            if row['spec'][name]:
                grouped[name][row['spec']['episode_index']].append(stats)
        if row['changed']:
            grouped['triggered'][row['spec']['episode_index']].append(stats)
    results = {}
    for group, episodes in grouped.items():
        if episodes:
            average = np.mean([np.mean(e, axis=0) for e in episodes.values()], axis=0)
            metrics = {arm: dict(gripper_errors_per_chunk=float(average[0, i]), translation_mae=float(average[1, i]),
                                 rotation_mae=float(average[2, i])) for i, arm in enumerate(ARMS)}
        else:
            metrics = {}
        results[group] = dict(episodes=len(episodes), windows=sum(map(len, episodes.values())), metrics=metrics)
    target = ROOT / 'verified.json'
    assert not target.exists()
    write(target, dict(only_original_clean=True, plan=lock['identity_sha256'], source_sha256=sha(source), results=results))
    print('FROZEN_GRASP_CLEAN_VERIFIED', results, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    for stage in ('fixture', 'freeze', 'run'):
        stages.add_parser(stage)
    stages.add_parser('audit').add_argument('job')
    args = vars(parser.parse_args())
    {'fixture': fixture, 'freeze': freeze, 'run': run, 'audit': audit}[args.pop('stage')](**args)
