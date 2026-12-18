"""Measure held-out clean cost and freeze a selection contract without Plus data."""

import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from v6.data import Windows
from v33.common import ROOT, digest, now, sha, write
from v124_future_noise_medoid.consensus import normalized_actions

from .retrieval import ALPHAS, HORIZON, fit, read_episode, self_test


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'


def metrics(prediction, reference, valid):
    error = np.abs(prediction[:, :6] - reference[:, :6])
    return dict(full=float(error[valid].mean()), first4=float(error[:4][valid[:4]].mean()))


def inside(samples, banks, val, cache):
    results = []
    lookup = {x['episode_index']: x for x in val.episodes}
    for index, episode, frame, kind in samples:
        if episode not in cache:
            cache[episode] = read_episode(val, lookup[episode])
        state, actions = cache[episode]
        support = lookup[episode]['instruction'].strip().lower()
        native = banks[support]
        past = state[frame - HORIZON] if frame >= HORIZON else None
        t = perf_counter()
        current, evidence = native.predict(state[frame], None)
        history, proof = native.predict(state[frame], past)
        elapsed = perf_counter() - t
        assert episode not in evidence['nearest_episodes'] and episode not in proof['nearest_episodes']
        if past is None:
            assert np.array_equal(current, history)
        frames = frame + np.arange(HORIZON)
        valid = frames < len(state)
        labels = normalized_actions(actions[np.minimum(frames, len(state) - 1)], val.stats)
        methods = {key: metrics(normalized_actions(pred, val.stats), labels, valid)
                   for key, pred in (('pose_only', current), ('observed_history', history), ('zero_physical', np.zeros((8, 7))))}
        results.append(dict(index=index, episode=episode, frame=frame, scope=kind, has_previous=past is not None,
                            metrics=methods, latency_seconds=elapsed, nearest=proof['nearest_episodes']))
    return results


def run():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert not PLAN.exists()
    tests = self_test()
    train, val = Windows('train'), Windows('validation')
    assert len(train.episodes) == 308 and len(val.episodes) == 71
    assert not {x['episode_index'] for x in train.episodes} & {x['episode_index'] for x in val.episodes}
    started = perf_counter()
    banks = fit(train)
    build = perf_counter() - started
    samples = []
    for i in range(len(val.episodes) * 2):
        spec = val.spec(i)
        samples.append((i, spec['episode_index'], spec['frame'], 'interior'))
    samples += [(i, e['episode_index'], 0, 'first') for i, e in enumerate(val.episodes)]
    points = inside(samples, banks, val, {})
    table = {}
    for scope in ('first', 'interior'):
        rows = [x for x in points if x['scope'] == scope]
        table[scope] = {name: {metric: mean(x['metrics'][name][metric] for x in rows) for metric in ('full', 'first4')}
                        for name in rows[0]['metrics']}
    r = dict(utc=now(), status='actual_clean_retrieval_audit', cpu_job=os.environ['SLURM_JOB_ID'],
             cpu_step=os.environ.get('SLURM_STEP_ID'), train_episodes=308, validation_episodes=71,
             train_pose_windows=sum(len(x.poses) for x in banks.values()), all_fit_data_clean=True,
             no_rgb_or_Plus_data=True, build_seconds=build, tests=tests, which_previous_frames=8,
             frozen_alphas=list(ALPHAS), table=table, rows=points, zero_train_updates=True)
    write(BASE / 'clean_retrieval_audit.json', r)
    checkpoint = json.loads((ROOT / 'alignment/v124_future_noise_medoid/plan.json').read_text())
    sources = [Path(__file__), BASE / 'retrieval.py', BASE / 'screen_gpu.py', BASE / 'SCREEN_GPU.sbatch',
               ROOT / 'dataset_split_v3.json', ROOT / 'alignment/v124_future_noise_medoid/plan.json', BASE / 'clean_retrieval_audit.json']
    p = dict(utc=now(), sources={str(s): sha(s) for s in sources}, controls=list(ALPHAS),
             native_checkpoint_sha256=checkpoint['checkpoint_sha256'], native_replay_fixtures=checkpoint['clean_replay_fixtures'],
             optimization_scope='closed-loop causal observed proprioception; native gripper; fixed raw RGB; no offline Plus data',
             clean_validation_samples=samples, no_model_updates=True,
             selection='Choose a positive alpha by lowest held-out interior first-four MAE, requiring at least one percent gain and <=1% loss on full interior and first-frame first-four MAE. Otherwise keep native and do not score a candidate.')
    p['identity_sha256'] = digest(p)
    write(PLAN, p)
    print(table,flush=True)


if __name__ == '__main__':
    run()
