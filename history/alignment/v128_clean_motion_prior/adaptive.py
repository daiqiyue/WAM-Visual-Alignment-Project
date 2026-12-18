"""Use the clean motion prior only for unusually strong action disagreement."""

from argparse import ArgumentParser
from dataclasses import replace
import json
import os
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v67_arps.utils import fingerprint
from v121_adapter_interpolation.evaluate_gpu import fixture_current
from v124_future_noise_medoid.consensus import normalized_actions
from v124_future_noise_medoid.screen import action_sha, checked as native_plan, restore

from .audit_cpu import BASE, metrics
from .retrieval import HORIZON, blend, fit
from .screen_gpu import checked as original_screen


PLAN = BASE / 'adaptive_plan.json'
MAX_ALPHA = .25
QUANTILE = .90


def distance(native, prior, stats):
    a, b = (normalized_actions(x, stats)[:4, :6] for x in (native, prior))
    return float(np.sqrt(np.mean((a - b) ** 2)))


def guarded(native, prior, stats, threshold):
    score = distance(native, prior, stats)
    alpha = min(MAX_ALPHA, .5 * (1. - threshold / score)) if score > threshold else 0.
    return blend(native, prior, alpha, stats), dict(score=score, calibrated_threshold=threshold, alpha=alpha)


def remove_episode(bank, episode):
    excluded = bank.episodes.index(episode)
    start, stop = bank.segments[excluded:excluded + 2]
    interval = np.r_[0:start, stop:len(bank.poses)]
    lengths = np.delete(np.diff(bank.segments), excluded)
    return replace(bank, poses=bank.poses[interval], motion=bank.motion[interval], histories=bank.histories[interval],
                   actions=bank.actions[interval], segments=np.r_[0, np.cumsum(lengths)],
                   episodes=bank.episodes[:excluded] + bank.episodes[excluded + 1:])


def freeze():
    assert not PLAN.exists()
    prior = original_screen()
    train, val = Windows('train'), Windows('validation')
    samples = []
    for task, group in train.groups.items():
        # Use each of the first eight clean training episodes per task, at start and two later phases.
        for point in group[:8]:
            for label, frame in (('first', 0), ('interior', point['length'] // 3), ('interior', 2 * point['length'] // 3)):
                assert label == 'first' or frame >= HORIZON
                samples.append(dict(task_index=task, episode_index=point['episode_index'], frame=frame, split='train', scope=label))
    assert len(samples) == 240 and len({p['episode_index'] for p in samples}) == 80
    assert not {p['episode_index'] for p in samples} & {p['episode_index'] for p in val.episodes}
    files = (Path(__file__), BASE / 'ADAPTIVE_GPU.sbatch', BASE / 'plan.json', BASE / 'retrieval.py', ROOT / 'dataset_split_v3.json')
    p = dict(utc=now(), sources={str(x): sha(x) for x in files}, native_checkpoint_sha256=prior['native_checkpoint_sha256'],
             clean_train_calibration=samples, clean_validation_samples=prior['clean_validation_samples'],
             native_replay_fixtures=prior['native_replay_fixtures'],
             calibration_quantile=QUANTILE, maximum_alpha=MAX_ALPHA,
             qualification='Independent clean action MAE at most 1.03x native in both scopes, first four and whole chunk; at least eight adjusted windows',
             train_reads_LiberoPlus=False, method='Threshold fitted on clean train with nearest neighbors excluding the query episode; exact original gripper and single visual draw')
    p['identity_sha256'] = digest(p)
    write(PLAN, p)


def checked():
    p = json.loads(PLAN.read_text())
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(file) == value for file, value in p['sources'].items())
    assert p['calibration_quantile'] == QUANTILE and p['maximum_alpha'] == MAX_ALPHA
    return p


def pair(rt, bank, data, spec, seed, excluded=None):
    item = data.at({k: spec[k] for k in ('task_index', 'episode_index', 'frame', 'split')})
    current = item['current']
    table, _ = data.episode(spec['episode_index'])
    idx = int(spec['frame'])
    previous = np.asarray(table['observation.state'].iloc[idx - HORIZON], dtype=np.float32) if idx >= HORIZON else None
    assert (spec['scope'] == 'first') == (previous is None)
    reference = excluded if excluded is not None else bank[current.instruction.strip().lower()]
    prior, details = reference.predict(current.proprio, previous)
    assert spec['episode_index'] not in details['nearest_episodes']
    return item, rt.predict_action(current, seed), prior


def run():
    device = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    orig = native_plan()
    assert orig['checkpoint_sha256'] == p['native_checkpoint_sha256']
    job = os.environ['SLURM_JOB_ID']
    out = BASE / f'ADAPTIVE_{job}'
    out.mkdir()
    rt = restore(out / 'runtime', orig)
    model_before = fingerprint(rt.model)
    fixture = {name: action_sha(rt.predict_action(fixture_current(info), info['video_seed']))
               for name, info in p['native_replay_fixtures'].items()}
    assert fixture == {name: f['expected_action_sha256'] for name, f in p['native_replay_fixtures'].items()}
    train, val = Windows('train'), Windows('validation')
    bank = fit(train)
    # Retain both the real train-fitted thresholds and each scalar's provenance.
    samples = []
    episode, excluded = None, None
    for i, spec in enumerate(p['clean_train_calibration']):
        if episode != spec['episode_index']:
            episode = spec['episode_index']
            task_bank = next(group for group in bank.values() if episode in group.episodes)
            excluded = remove_episode(task_bank, episode)
        _, native, prior = pair(rt, bank, train, spec, 308_000 + i, excluded=excluded)
        samples.append(dict(spec, distance=distance(native, prior, rt.adapter.stats)))
        if len(samples) % 40 == 0:
            write(out / 'progress.json', dict(phase='clean_train_calibration', completed=len(samples)))
            print('CLEAN_PRIOR_TRAIN_CALIBRATION', len(samples), flush=True)
    thresholds = {s: float(np.quantile([x['distance'] for x in samples if x['scope'] == s], QUANTILE)) for s in ('first', 'interior')}
    write(out / 'thresholds.json', dict(thresholds=thresholds, samples=samples, train_only=True))
    assert min(thresholds.values()) > 0
    tasks = {r['episode_index']: r['task_index'] for r in val.episodes}
    rows = []
    for index, episode, frame, scope in sorted(p['clean_validation_samples'], key=lambda r: (r[1], r[2])):
        spec = dict(task_index=tasks[episode], episode_index=episode, frame=frame, split='validation', scope=scope)
        item, native, prior = pair(rt, bank, val, spec, 900 + index + (10_000 if scope == 'first' else 0))
        action, evidence = guarded(native, prior, rt.adapter.stats, thresholds[scope])
        assert np.array_equal(native[:, 6], action[:, 6])
        if evidence['alpha'] == 0.:
            assert np.array_equal(native, action)
        valid = item['action_mask'][:, 0].astype(bool)
        original = metrics(normalized_actions(native, rt.adapter.stats), item['actions'], valid)
        condition = metrics(normalized_actions(action, rt.adapter.stats), item['actions'], valid)
        rows.append(dict(sample=index, **spec, native=original, candidate=condition, evidence=evidence))
        if len(rows) % 40 == 0:
            write(out / 'progress.json', dict(phase='heldout_clean_validation', completed=len(rows)))
            print('CLEAN_PRIOR_ADAPTIVE_VALIDATION', len(rows), flush=True)
    table = {}
    for scope in ('first', 'interior'):
        kept = [x for x in rows if x['scope'] == scope]
        table[scope] = {key: {metric: mean(x[key][metric] for x in kept) for metric in ('full', 'first4')}
                        for key in ('native', 'candidate')}
    adjusted = sum(x['evidence']['alpha'] > 0 for x in rows)
    eligible = adjusted >= 8 and all(v['candidate'][k] <= 1.03 * v['native'][k] for v in table.values() for k in ('full', 'first4'))
    assert fingerprint(rt.model) == model_before and len(rows) == 213 and len(tasks) == 71
    write(out / 'completed.json', dict(utc=now(), status='completed_clean_only_adaptive_prior_screen', job=job,
          plan_sha256=p['identity_sha256'], thresholds_sha256=sha(out / 'thresholds.json'),
          thresholds=thresholds, calibration_train_episodes=80, calibration_train_windows=len(samples),
          independent_clean_validation_episodes=71, independent_clean_windows=len(rows),
          intervals_where_policy_modified=adjusted, native_action_replays_exact=True, no_checkpoint_change=True,
          Plus_selection_or_rollouts=False, eligible_for_paired_clean_closedloop=eligible, rows=rows, table=table))
    print(table, 'adjusted', adjusted, 'eligible', eligible, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    freeze() if parser.parse_args().freeze else run()
