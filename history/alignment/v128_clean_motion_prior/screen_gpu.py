"""Screen a proprioceptive prior blended with the unchanged native policy."""

import json
import os
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from v6.data import Windows
from v33.common import allocation, digest, now, sha, write
from v67_arps.utils import fingerprint
from v121_adapter_interpolation.evaluate_gpu import fixture_current
from v124_future_noise_medoid.consensus import normalized_actions
from v124_future_noise_medoid.screen import action_sha, checked as native_plan, restore

from .audit_cpu import BASE, PLAN, metrics
from .retrieval import ALPHAS, HORIZON, blend, fit


def checked():
    p = json.loads(PLAN.read_text())
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(path) == value for path, value in p['sources'].items())
    assert p['controls'] == list(ALPHAS)
    return p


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
    original = native_plan()
    assert original['checkpoint_sha256'] == p['native_checkpoint_sha256']
    rt = restore(out / 'runtime', original)
    fixed_weights = fingerprint(rt.model)
    draws = {key: action_sha(rt.predict_action(fixture_current(info), info['video_seed']))
             for key, info in p['native_replay_fixtures'].items()}
    assert draws == {key: info['expected_action_sha256'] for key, info in p['native_replay_fixtures'].items()}
    train, val = Windows('train'), Windows('validation')
    banks = fit(train)
    lookup = {s['episode_index']: s for s in val.episodes}
    results = []
    samples = sorted(p['clean_validation_samples'], key=lambda sample: (sample[1], sample[2]))
    for index, episode, frame, scope in samples:
        info = lookup[episode]
        item = val.at(dict(episode_index=episode, frame=frame, task_index=info['task_index'], split='validation'))
        current = item['current']
        baseline = rt.predict_action(current, 900 + index + (10_000 if scope == 'first' else 0))
        table, _ = val.episode(episode)
        previous = np.asarray(table['observation.state'].iloc[frame - HORIZON], dtype=np.float32) if frame >= HORIZON else None
        started = perf_counter()
        reference, history = banks[current.instruction.strip().lower()].predict(current.proprio, previous)
        elapsed = perf_counter() - started
        assert episode not in history['nearest_episodes']
        stats = rt.adapter.stats
        valid = item['action_mask'][:, 0].astype(bool)
        values = {}
        for alpha in ALPHAS:
            selected = blend(baseline, reference, alpha, stats)
            assert np.array_equal(selected[:, 6], baseline[:, 6])
            if alpha == 0.:
                assert np.array_equal(selected, baseline)
            values[str(alpha)] = metrics(normalized_actions(selected, stats), item['actions'], valid)
        results.append(dict(index=index, episode=episode, frame=frame, scope=scope, latency_seconds=elapsed,
                            has_observed_prior_history=previous is not None, values=values))
        if len(results) % 20 == 0:
            write(out / 'progress.json', dict(utc=now(), clean_validation_windows=len(results), job=job))
            print('CLEAN_PRIOR_GPU_VALIDATION_WINDOWS', len(results), flush=True)
    assert len(results) == 213 and len({r['episode'] for r in results}) == 71 and fingerprint(rt.model) == fixed_weights
    table = {}
    for scope in ('first', 'interior'):
        rows = [r for r in results if r['scope'] == scope]
        table[scope] = {str(a): {k: mean(r['values'][str(a)][k] for r in rows) for k in ('full', 'first4')}
                        for a in ALPHAS}
    start, inside = table['first'], table['interior']
    eligible = [a for a in ALPHAS[1:] if inside[str(a)]['first4'] <= .99 * inside['0.0']['first4']
                and inside[str(a)]['full'] <= 1.01 * inside['0.0']['full']
                and start[str(a)]['first4'] <= 1.01 * start['0.0']['first4']]
    selected = min(eligible, key=lambda a: (inside[str(a)]['first4'], a)) if eligible else 0.
    write(out / 'completed.json', dict(utc=now(), status='verified_clean_native_and_motion_prior_screen', job=job,
          plan_sha256=p['identity_sha256'], source_model_sha256=p['native_checkpoint_sha256'], table=table, rows=results,
          local_retrieval_mean_seconds=mean(r['latency_seconds'] for r in results), selected_alpha=selected,
          native_fixtures_exact=True, native_weights_unchanged=True, online_teacher=False, Plus_inputs_or_rollouts=0))
    print(table, selected, flush=True)


if __name__ == '__main__':
    run()
