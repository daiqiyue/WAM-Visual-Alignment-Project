"""Factorial age test of the three genuine observation streams before grasp."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import combinations, product
import os
from pathlib import Path

import numpy as np

from v33.common import allocation, digest, sha, write
from v124_future_noise_medoid.consensus import normalized_actions
from v166_clean_object_motion_readout.probe import slurm_done
from v326_native_wrist_checkpoint_mix import mix
from v363_shared_noise_flow.coupled import Coupled, physical
from v435_frozen_grasp_agreement import screen


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
SOURCE = screen.ROOT / 'GPU_7248888/completed.json'
GROUPS = ('event', 'regular')
STREAMS = ('external', 'wrist', 'proprio')
CONDITIONS = list(product((0, 1), repeat=3))
LAG = 8
read = mix.read


def freeze():
    for name, choice in zip(STREAMS, range(3), strict=True):
        contrasts = effect_matrix([[2 * row[choice] for row in CONDITIONS]])
        assert all(d.tolist() == [2.0 if label == name else 0.0] for label, d in contrasts.items())
    held = screen.checked()
    pack = read(SOURCE)
    qualified = screen.ROOT / 'verified.json'
    assert read(qualified)['source_sha256'] == sha(SOURCE)
    assert pack['plan'] == held['identity_sha256'] and pack['endpoints_exact']
    assert held['new_updates'] == held['plus_inputs'] == 0
    assert len(pack['rows']) == 212
    groups = {k: [] for k in GROUPS}
    for group in GROUPS:
        by_episode = {}
        for item in pack['rows']:
            t = item['spec']
            if t[group] and t['frame'] >= LAG:
                by_episode.setdefault(t['episode_index'], t)
        groups[group] = list(by_episode.values())
    assert len(groups['event']) == len(groups['regular']) == 71
    files = (SOURCE, qualified, screen.PLAN, Path(screen.__file__), mix.PLAN, Path(__file__), ROOT / 'GPU.sbatch', ROOT / 'CPU.sbatch')
    p = dict(groups=groups, streams=STREAMS, conditions=CONDITIONS, lag_steps=LAG,
             checkpoint_sha256=mix.checked()['native']['receipt']['sha256'],
             no_plus_inputs=True, new_updates=0, new_scores=0, changes_use_earlier_original_observations=True,
             sources={str(path): sha(path) for path in files})
    p['identity_sha256'] = digest(p)
    assert not PLAN.exists()
    write(PLAN, p)
    print('GRASP_OBSERVATION_TIMING_LOCKED', p['identity_sha256'], flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(path) == value for path, value in p['sources'].items())
    return p


def run(group):
    import torch
    from v6.data import Windows
    from v259_gallery_attention import probe
    from wrappers.models import CurrentObservation

    allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    assert 'H100' in torch.cuda.get_device_name().upper()
    locked, endpoints = checked(), mix.checked()
    point = endpoints['native']
    assert point['receipt']['sha256'] == locked['checkpoint_sha256']
    out = ROOT / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    runtime = mix.native.restored(out, {'checkpoint': point['receipt']['sha256']}, point, probe.checked())
    frozen = Coupled(runtime, endpoints)
    assert frozen.weights.fingerprint(runtime.model) == point['fingerprint']
    clips = Windows('validation')
    prior = {(r['spec']['episode_index'], r['spec']['frame']): r for r in read(SOURCE)['rows']}
    fields = ('image', 'wrist_image', 'proprio')
    rows = []
    with torch.no_grad():
        for spec in locked['groups'][group]:
            ep, frame = spec['episode_index'], spec['frame']
            current = clips.at(spec)
            past = clips.at(dict(spec, frame=frame - LAG))
            assert current['episode_index'] == past['episode_index'] == ep
            assert current['current_index'] == frame and past['current_index'] == frame - LAG
            actual, older = current['current'], past['current']
            assert actual.instruction == older.instruction
            seed = 810000 + 2000 * ep + frame
            expected = prior[ep, frame]
            assert expected['seed'] == seed and expected['target'] == current['actions'][:, :7].tolist()
            results = []
            for condition in CONDITIONS:
                pixels = [getattr((actual, older)[age], field) for age, field in zip(condition, fields, strict=True)]
                observation = CurrentObservation(*pixels, actual.instruction)
                cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
                memory = mix.native.memory(runtime, observation, seed)
                actions = physical(frozen.sample(observation, seed, {'anchor': memory}, 0.0), runtime.adapter.stats)
                assert torch.equal(cpu, torch.get_rng_state()) and torch.equal(gpu, torch.cuda.get_rng_state())
                results.append(normalized_actions(actions, runtime.adapter.stats).tolist())
            np.testing.assert_array_equal(np.asarray(results[0]), np.asarray(expected['predictions'][0]))
            rows.append(dict(spec=spec, past=frame-LAG, seed=seed, plans=results))
            if len(rows) % 10 == 0:
                print('GRASP_OBSERVATION_TIMING_ROWS', group, len(rows), flush=True)
        assert frozen.weights.mode == 'anchor' and frozen.weights.fingerprint(runtime.model) == point['fingerprint']
    write(out / 'completed.json', dict(group=group, plan=locked['identity_sha256'], rows=rows,
                                       zero_updates=True, no_plus_inputs=True, grip_mask=runtime.adapter.stats['mask'][6]))
    print('GRASP_OBSERVATION_TIMING_COMPLETE', group, len(rows), flush=True)


def effect_matrix(errors):
    magnitudes = np.asarray(errors)
    contrasts = {}
    for count in range(1, 4):
        for indices in combinations(range(3), count):
            signs = [np.prod([2 * row[i] - 1 for i in indices]) for row in CONDITIONS]
            contrasts['×'.join(STREAMS[i] for i in indices)] = magnitudes @ (np.asarray(signs) / 4.0)
    return contrasts


def audit(event_job, regular_job):
    p = checked()
    prior = {(r['spec']['episode_index'], r['spec']['frame']): r for r in read(SOURCE)['rows']}
    groups, sources = {}, {}
    rng = np.random.default_rng(437)
    for group, job in zip(GROUPS, (event_job, regular_job), strict=True):
        slurm_done(job)
        src = ROOT / f'GPU_{job}/completed.json'
        sources[str(src)] = sha(src)
        packet = read(src)
        assert packet['plan'] == p['identity_sha256'] and packet['group'] == group
        assert packet['zero_updates'] and packet['no_plus_inputs'] and not packet['grip_mask']
        assert [r['spec'] for r in packet['rows']] == p['groups'][group]
        errors = defaultdict(list)
        for r in packet['rows']:
            spec = r['spec']
            ep, frame = spec['episode_index'], spec['frame']
            expected = prior[ep, frame]
            assert r['past'] == frame - LAG and expected['seed'] == r['seed']
            a = np.asarray(r['plans'])
            assert a.shape == (8, 8, 7) and np.isfinite(a).all()
            np.testing.assert_array_equal(a[0], expected['predictions'][0])
            pred = a[:, :4]
            t = np.asarray(expected['target'])[:4]
            assert all(all(m) for m in expected['mask'][:4])
            actual_close, expected_close = pred[..., 6] < .5, t[..., 6] < .5
            errors['late_gripper'].append((~actual_close & expected_close).sum(axis=1))
            errors['early_gripper'].append((actual_close & ~expected_close).sum(axis=1))
            errors['translation_mae'].append(np.abs(pred[..., :3] - t[..., :3]).mean(axis=(1, 2)))
            if group == 'event':
                assert not expected_close[:2].any() and expected_close[2:].all()
        late, early = (np.asarray(errors[name]) for name in ('late_gripper', 'early_gripper'))
        grip = late + early
        conditions = {'/'.join(str(v) for v in arm): dict(gripper_per_chunk=float(grip[:, i].mean()),
                                                          first_four_exact=int(np.count_nonzero(grip[:, i] == 0)),
                                                          missed_closes=int(late[:, i].sum()),
                                                          premature_closes=int(early[:, i].sum()),
                                                          xyz_mae=float(np.asarray(errors['translation_mae'])[:, i].mean()))
                      for i, arm in enumerate(CONDITIONS)}
        samples = rng.integers(len(grip), size=(20_000, len(grip)))
        effects = {name: dict(mean=float(d.mean()), episode_interval=np.quantile(d[samples].mean(axis=1), (.025, .975)).tolist())
                   for name, d in effect_matrix(grip).items()}
        groups[group] = dict(episodes=len(grip), locks=conditions, gripper_factorial_descriptive=effects)
    target = ROOT / 'verified.json'
    assert not target.exists()
    write(target, dict(groups=groups, conditions=CONDITIONS, streams=STREAMS, lag_steps=LAG, sources=sources,
                       original_clean_only=True, archived_native_actions_exact=True, new_updates=0, scored_rollouts=0))
    print('GRASP_OBSERVATION_TIMING_VERIFIED', {k: {i: x['first_four_exact'] for i, x in g['locks'].items()}
                                                for k, g in groups.items()}, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='stage', required=True)
    modes.add_parser('freeze')
    modes.add_parser('run').add_argument('group', choices=GROUPS)
    a = modes.add_parser('audit')
    a.add_argument('event_job')
    a.add_argument('regular_job')
    args = vars(cli.parse_args())
    {'freeze': freeze, 'run': run, 'audit': audit}[args.pop('stage')](**args)
