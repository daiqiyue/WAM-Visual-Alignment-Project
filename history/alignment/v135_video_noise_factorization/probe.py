"""Separate observed VAE sampling from future latent noise at the native actor."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
from statistics import mean, median
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v121_adapter_interpolation.evaluate_gpu import fixture_current
from v124_future_noise_medoid import screen as prior
from v124_future_noise_medoid.consensus import DRAW_OFFSETS, choose, normalized_actions


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
SCREEN = prior.BASE / 'GPU_7190617/completed.json'
RULES = {
    'joint': ((0, 0), (1, 1), (2, 2)),
    'future_only': ((0, 0), (0, 1), (0, 2)),
    'observation_only': ((0, 0), (1, 0), (2, 0)),
}


def assemble(observed, future):
    # forward_video multiplies cond by mask and z by (1-mask).
    return dict(observed, z=future['z'])


def self_test():
    mask = torch.tensor([1., 0.])
    first = dict(mask=mask, cond=torch.tensor([1., 2.]), z=torch.tensor([3., 4.]))
    second = dict(mask=mask, cond=torch.tensor([5., 6.]), z=torch.tensor([7., 8.]))
    for observed, future, expected in ((first, second, [1., 8.]), (second, first, [5., 4.])):
        state = assemble(observed, future)
        assert (state['mask'] * state['cond'] + (1 - state['mask']) * state['z']).tolist() == expected
        assert state['cond'] is observed['cond'] and state['z'] is future['z']
    assert first['z'].tolist() == [3., 4.] and second['z'].tolist() == [7., 8.]


def freeze():
    assert not PLAN.exists()
    self_test()
    native = prior.checked()
    historical = read(SCREEN)
    assert historical['plan_sha256'] == native['identity_sha256'] and historical['parameter_sha_unchanged']
    assert [row['index'] for row in historical['rows']] == native['validation_indices']
    files = (Path(__file__), BASE / 'SCREEN_GPU.sbatch', prior.PLAN, SCREEN,
             ROOT / 'alignment/src/runtime.py', ROOT / 'alignment/v6/runtime.py',
             ROOT / 'phase1/vendor/DiT4DiT/DiT4DiT/model/modules/vlm/Cosmos25.py')
    plan = dict(utc=now(), checkpoint=native['checkpoint_sha256'], indices=native['validation_indices'],
                offsets=list(DRAW_OFFSETS), rules={key: [list(x) for x in pairs] for key, pairs in RULES.items()},
                clean_LIBERO10_only=True, observed_RGB='current only, original pixel array',
                action_seed='canonical video seed + 1 for all seven branches',
                selection='Among the two new rules, require both MAEs below anchor; then minimize full MAE, breaking ties by first four then name.',
                no_OOD_for_selection=True, sources={str(path): sha(path) for path in files})
    plan['identity_sha256'] = digest(plan)
    write(PLAN, plan)


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({key: value for key, value in plan.items() if key != 'identity_sha256'})
    assert all(sha(path) == expected for path, expected in plan['sources'].items())
    assert plan['rules'] == {key: [list(x) for x in pairs] for key, pairs in RULES.items()}
    return plan


def sample_draws(runtime, current, seed, rules=RULES):
    started = monotonic()
    inputs = [runtime.prepare_current(current, seed + offset, 1) for offset in DRAW_OFFSETS]
    reference = inputs[0]
    observed_mask = reference['mask'].bool().expand_as(reference['cond'])
    assert observed_mask.any() and (~observed_mask).any()
    for other in inputs[1:]:
        for key in ('mask', 'indicator', 'prompt'):
            assert torch.equal(reference[key], other[key]), key
        assert torch.equal(reference['scheduler'].sigmas, other['scheduler'].sigmas)
        assert not torch.equal(reference['cond'][observed_mask], other['cond'][observed_mask])
        assert not torch.equal(reference['z'][~observed_mask], other['z'][~observed_mask])
    torch.cuda.synchronize()
    time_prepare = monotonic() - started
    pairs = dict.fromkeys(pair for sequence in rules.values() for pair in sequence)
    blocks, seconds = {}, {}
    for observed_index, future_index in pairs:
        prepared = assemble(inputs[observed_index], inputs[future_index])

        def prepared_for(observation, requested_seed, steps):
            assert observation is current and requested_seed == seed and steps == 1
            return prepared

        started = monotonic()
        with patch.object(runtime, 'prepare_current', new=prepared_for):
            chunk = runtime.predict_action(current, seed)
        assert chunk.shape == (8, 7) and np.isfinite(chunk).all()
        assert runtime.model.action_model._memories is None
        assert runtime.model.action_model.routing_trace == list(range(8)) * 4
        torch.cuda.synchronize()
        blocks[observed_index, future_index] = chunk
        seconds[observed_index, future_index] = monotonic() - started
    return blocks, seconds, time_prepare


def joint_replay(runtime, fixtures):
    for fixture in fixtures.values():
        current = fixture_current(fixture)
        seed = fixture['video_seed']
        direct, _ = runtime.draws(current, seed)
        before = torch.get_rng_state(), torch.cuda.get_rng_state()
        blocks, _, _ = sample_draws(runtime, current, seed)
        assert prior.action_sha(blocks[0, 0]) == fixture['expected_action_sha256']
        assert all(np.array_equal(blocks[i, i], direct[i]) for i in range(3))
        assert torch.equal(before[0], torch.get_rng_state()) and torch.equal(before[1], torch.cuda.get_rng_state())


def run():
    dev = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan, native = checked(), prior.checked()
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    runtime = prior.restore(out / 'runtime', native)
    snapshots = {key: value.detach().cpu().clone() for key, value in runtime.model.named_parameters() if value.requires_grad}
    assert len(snapshots) == 336 and runtime.teacher is None
    runtime.model.eval().requires_grad_(False)
    joint_replay(runtime, native['clean_replay_fixtures'])
    validation = Windows('validation')
    previous = {row['index']: row for row in read(SCREEN)['rows']}
    rows = []
    for index in plan['indices']:
        item = validation.get(index)
        assert item['split'] == 'validation'
        blocks, seconds, prepare = sample_draws(runtime, item['current'], 900 + index)
        anchor = blocks[0, 0]

        def action_losses(chunk):
            normalized = normalized_actions(chunk, runtime.adapter.stats)
            return prior.losses(normalized, item['actions'], item['action_mask'])

        result = {'anchor': dict(zip(('full', 'first_four'), action_losses(anchor), strict=True))}
        for name, pairs in RULES.items():
            picked, chunk, distances = choose(np.stack([blocks[pair] for pair in pairs]), runtime.adapter.stats)
            full, first = action_losses(chunk)
            result[name] = dict(full=full, first_four=first, picked=picked, costs=distances.tolist(),
                                gripper_changed=not np.array_equal(chunk[:, 6], anchor[:, 6]),
                                action_changed=not np.array_equal(chunk, anchor),
                                action_sha256=prior.action_sha(chunk),
                                three_draw_seconds=prepare + sum(seconds[pair] for pair in pairs))
        expected = previous[index]
        assert item['episode_index'] == expected['episode_index'] and item['key'] == expected['sample']
        assert result['joint']['picked'] == expected['selected']
        for value, field in ((result['anchor']['full'], 'original_full_MAE'),
                             (result['anchor']['first_four'], 'original_first_four_MAE'),
                             (result['joint']['full'], 'consensus_full_MAE'),
                             (result['joint']['first_four'], 'consensus_first_four_MAE')):
            assert abs(value - expected[field]) < 1e-12, (index, field, value, expected[field])
        rows.append(dict(index=index, episode_index=item['episode_index'], sample=item['key'], results=result))
        if len(rows) % 20 == 0:
            write(out / 'progress.json', dict(utc=now(), windows=len(rows), new_rollouts=0))
    assert len(rows) == 142 and len({row['episode_index'] for row in rows}) == 71
    parameters = dict(runtime.model.named_parameters())
    assert all(torch.equal(value, parameters[key].detach().cpu())
               for key, value in snapshots.items())
    metrics = {}
    for name in ('anchor', *RULES):
        selected = [row['results'][name] for row in rows]
        entry = {key: mean(row[key] for row in selected) for key in ('full', 'first_four')}
        if name != 'anchor':
            entry.update(changed=sum(row['action_changed'] for row in selected),
                         gripper_changed=sum(row['gripper_changed'] for row in selected),
                         timing_median=median(row['three_draw_seconds'] for row in selected),
                         picked=dict(Counter(row['picked'] for row in selected)))
        metrics[name] = entry
    eligible = [name for name in ('future_only', 'observation_only')
                if all(metrics[name][key] < metrics['anchor'][key] for key in ('full', 'first_four'))]
    selected = min(eligible, key=lambda name: (metrics[name]['full'], metrics[name]['first_four'], name), default=None)
    write(out / 'completed.json', dict(utc=now(), job=os.environ['SLURM_JOB_ID'], node=dev['NodeList'],
          plan_sha256=plan['identity_sha256'], all_joint_historical_window_metrics_exact=True,
          historical_replays=2, tuned_weights_unchanged=True, new_updates=0, new_rollouts=0,
          candidate_for_fixed_development=selected, metrics=metrics, rows=rows))
    print(metrics, selected, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    freeze() if parser.parse_args().freeze else run()
