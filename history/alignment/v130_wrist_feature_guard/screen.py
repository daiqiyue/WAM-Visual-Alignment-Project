"""Fit robust bounds on clean H17 wrist features and test held-out actions."""

from argparse import ArgumentParser
import os
from pathlib import Path
from statistics import mean, median
import time

import numpy as np
import torch

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v67_arps.utils import fingerprint
from v100_native_relation_evaluation.inference import pinned_model
from v121_adapter_interpolation.evaluate_gpu import fixture_current
from v124_future_noise_medoid.consensus import normalized_actions
from v124_future_noise_medoid.screen import action_sha, checked as base_plan, losses, restore
from v94_parallel_predictive_evaluation.result_audit.audit import read

from .guard import MAX_SHRINK, QUANTILE, Guard, Moments, distance, self_test


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'


def split():
    train, validation = Windows('train'), Windows('validation')
    train_eps = set(e['episode_index'] for e in train.episodes)
    val_eps = set(e['episode_index'] for e in validation.episodes)
    assert len(train_eps) == 308 and len(val_eps) == 71 and not train_eps & val_eps
    by_episode = {}
    for i in range(1000):
        spec = train.spec(i)
        by_episode.setdefault(spec['episode_index'], spec)
        if set(by_episode) == train_eps:
            break
    assert set(by_episode) == train_eps
    locations, radii = [], []
    for task in range(10):
        windows = sorted([row for row in by_episode.values() if row['task_index']==task],
                         key=lambda row: digest(['v130', row['episode_index']]))
        for index, row in enumerate(windows):
            (radii if index % 4 == 0 else locations).append(row)
    assert len(locations) + len(radii) == len(train_eps)
    return locations, radii


def freeze():
    assert not PLAN.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    locations, radii = split()
    _, model = pinned_model('none')
    base = base_plan()
    assert base['checkpoint_sha256'] == model['sha256'] and len(base['validation_indices']) == 142
    files = [Path(__file__), BASE/'guard.py', BASE/'SCREEN_GPU.sbatch', ROOT/'dataset_split_v3.json',
             ROOT/'alignment/v124_future_noise_medoid/plan.json', ROOT/'alignment/v98_native_relation_qualification/runtime.py',
             ROOT/'alignment/v7/runtime.py', ROOT/'alignment/v7/readout.py']
    record = dict(utc=now(), native_checkpoint_sha256=model['sha256'], scope='only unmodified clean LIBERO-10 demonstrations',
                  sources={str(x): sha(x) for x in files}, tests=self_test(), moment_fit=locations, radius_fit=radii,
                  heldout=base['validation_indices'], ray_quantile=QUANTILE, max_shrink=MAX_SHRINK,
                  action_limit=1.03, online_input='existing single-draw H17 memory from the current observation',
                  Plus_used_in_fit_or_selection=False, evaluator='native action head with one shared additive wrist correction before eight K/V readers')
    record['identity_sha256'] = digest(record)
    write(PLAN, record)
    print(f'Locked {len(locations)} location-fit and {len(radii)} radius-fit clean episodes, plus 142 clean held-out windows.')


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(path) == expected for path, expected in p['sources'].items())
    return p


def seed_for(spec):
    return 130000 + spec['episode_index']


@torch.no_grad()
def fit(rt, plan):
    train = Windows('train')
    assert {r['episode_index'] for r in train.episodes} == {r['episode_index'] for r in plan['moment_fit'] + plan['radius_fit']}
    moments = Moments()
    for i, spec in enumerate(plan['moment_fit']):
        frame = train.at(spec)['current']
        features, proof = rt.action_conditioning_pass(frame, seed_for(spec))
        assert not proof['GT_future_in_condition']
        moments.add(features[17])
        if (i+1) % 50 == 0:
            print('CLEAN_MOMENTS', i+1, flush=True)
    center, scale = moments.ready()
    radii = []
    for spec in plan['radius_fit']:
        features, proof = rt.action_conditioning_pass(train.at(spec)['current'], seed_for(spec))
        assert not proof['GT_future_in_condition']
        radii.append(distance(features[17], center, scale)[0])
    radius = torch.quantile(torch.stack(radii), plan['ray_quantile'], dim=0).clamp_min(.1)
    assert center.shape == scale.shape == (2, 14, 14, 2048) and radius.shape == (2, 14, 14)
    assert all(torch.isfinite(value).all() for value in (center, scale, radius))
    assert train.coverage_report()['unique_episodes'] == 308
    return Guard(center, scale, radius)


class Readout:
    def __init__(self, rt, guard):
        self.original = rt.memories
        self.guard = guard
        self.enabled = False
        self.stats = None

    def __call__(self, features, current):
        memories = self.original(features, current)
        if not self.enabled:
            return memories
        adjusted, shrink, ratio, represented = self.guard.modify(features[17], memories)
        self.stats = dict(active=int((shrink > 0).sum()), represented=int(represented.sum()),
                          max_shrink=float(shrink.max()), mean_distance=float(ratio.mean()))
        return adjusted


def guard_fingerprints(guard):
    return {k: action_sha(getattr(guard, k).detach().cpu().numpy()) for k in ('mean', 'scale', 'radius')}


@torch.no_grad()
def run():
    device = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    job = os.environ['SLURM_JOB_ID']
    out = BASE / f'GPU_{job}'
    out.mkdir()
    native = base_plan()
    assert native['checkpoint_sha256'] == p['native_checkpoint_sha256']
    rt = restore(out / 'runtime', native)
    before = fingerprint(rt.model)
    guard = fit(rt, p)
    readout = Readout(rt, guard)
    rt.memories = readout
    for name, fixture in native['clean_replay_fixtures'].items():
        current = fixture_current(fixture)
        start_cpu, start_cuda = torch.get_rng_state(), torch.cuda.get_rng_state()
        original = rt.predict_action(current, fixture['video_seed'])
        assert action_sha(original) == fixture['expected_action_sha256'], name
        readout.enabled = True
        adjusted = rt.predict_action(current, fixture['video_seed'])
        assert np.all(np.isfinite(adjusted)) and rt.model.action_model.routing_trace==list(range(8))*4
        assert rt.model.action_model._memories is None
        readout.enabled = False
        assert np.array_equal(original, rt.predict_action(current, fixture['video_seed']))
        assert torch.equal(start_cpu, torch.get_rng_state()) and torch.equal(start_cuda, torch.cuda.get_rng_state())
    val, rows = Windows('validation'), []
    for index in p['heldout']:
        item = val.get(index)
        seed = 900 + index
        current = item['current']
        timings = []
        native_adjusted = []
        for enable in (False, True):
            readout.enabled = enable
            torch.cuda.synchronize()
            start = time.monotonic()
            native_adjusted.append(rt.predict_action(current, seed))
            torch.cuda.synchronize()
            timings.append(time.monotonic()-start)
        original, adjusted = native_adjusted
        a, b = losses(normalized_actions(original, rt.adapter.stats), item['actions'], item['action_mask'])
        c, d = losses(normalized_actions(adjusted, rt.adapter.stats), item['actions'], item['action_mask'])
        if readout.stats['represented'] == 0:
            assert np.array_equal(original, adjusted)
        rows.append(dict(index=index, episode=item['episode_index'], key=item['key'],
                         native_full=a, native_first4=b, guard_full=c, guard_first4=d,
                         action_changed=not np.array_equal(original, adjusted),
                         gripper_changed=not np.array_equal(original[:, 6], adjusted[:, 6]),
                         timings=timings, **readout.stats))
    assert len(rows) == 142 and len({r['episode'] for r in rows}) == 71
    assert fingerprint(rt.model) == before and rt.teacher is None
    metrics = {key: mean(r[key] for r in rows) for key in ('native_full', 'native_first4', 'guard_full', 'guard_first4')}
    passed = all(metrics[f'guard_{k}'] <= p['action_limit'] * metrics[f'native_{k}'] for k in ('full', 'first4'))
    result = dict(utc=now(), status='completed_clean_only_wrist_guard_fit_and_screen', job=job, node=device['NodeList'],
                  plan_sha256=p['identity_sha256'], guard_sha256=guard_fingerprints(guard),
                  native_parameters_unchanged=True, metrics=metrics, heldout_clean_gate_passed=passed,
                  changed=sum(r['action_changed'] for r in rows), native_median_seconds=median(r['timings'][0] for r in rows),
                  guard_median_seconds=median(r['timings'][1] for r in rows), rows=rows,
                  model_weight_updates=0, new_rollouts=0, used_Plus_data=False, shared_files_written=False)
    write(out/'completed.json', result)
    print(metrics, passed, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('--freeze', action='store_true')
    freeze() if cli.parse_args().freeze else run()
