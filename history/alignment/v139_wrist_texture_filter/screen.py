"""Screen a fixed current-frame texture filter with restored native weights."""

import argparse
from dataclasses import replace
import os
from pathlib import Path
from statistics import mean, median
from time import monotonic

import cv2
import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
ARMS = ('native', 'wrist', 'external')
FILTER = dict(d=7, sigmaColor=20, sigmaSpace=2, borderType=cv2.BORDER_REFLECT_101)
CLEAN_LIMIT = 1.03
HISTORICAL = ROOT / 'alignment/v124_future_noise_medoid/GPU_7190617/completed.json'


def filtered(rgb):
    assert rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[-1] == 3
    return cv2.bilateralFilter(np.ascontiguousarray(rgb), **FILTER)


def observation(current, arm):
    if arm == 'native':
        return current
    if arm == 'wrist':
        return replace(current, wrist_image=filtered(current.wrist_image))
    if arm == 'external':
        return replace(current, image=filtered(current.image))
    raise ValueError(arm)


def tests():
    from wrappers.models import CurrentObservation

    flat = np.full((32, 32, 3), 83, np.uint8)
    assert np.array_equal(filtered(flat), flat)
    levels = np.full_like(flat, 45)
    levels[:, 16:] = 205
    fine_pattern = np.where((np.indices(levels.shape[:2]).sum(0) % 2)[..., None], -4, 4)
    textured = (levels + fine_pattern).astype(np.uint8)
    result = filtered(textured)
    assert result.shape == textured.shape and result.dtype == textured.dtype
    assert np.array_equal(result, filtered(textured))
    assert np.abs(result.astype(float)-levels).mean() < np.abs(textured.astype(float)-levels).mean()
    assert result[:, 16, :].mean() - result[:, 15, :].mean() >= 150
    proprio = np.arange(8)
    current = CurrentObservation(flat, textured, proprio, 'test')
    assert observation(current, 'native') is current
    wrist, external = observation(current, 'wrist'), observation(current, 'external')
    assert wrist.image is flat and external.wrist_image is textured
    assert wrist.proprio is external.proprio is proprio and wrist.instruction == external.instruction == current.instruction
    assert np.array_equal(current.wrist_image, textured) and np.array_equal(wrist.wrist_image, result)
    return dict(flat_exact=True, preserves_high_contrast_edge=True, reduces_small_texture=True,
                leaves_other_camera_and_state_untouched=True, uses_no_random_draw=True)


def freeze():
    from v124_future_noise_medoid import screen as native

    assert not PLAN.exists()
    source = native.checked()
    historical = read(HISTORICAL)
    assert historical['plan_sha256'] == source['identity_sha256']
    assert historical['parameter_sha_unchanged'] and len(source['validation_indices']) == 142
    assert [row['index'] for row in historical['rows']] == source['validation_indices']
    files = (Path(__file__), BASE / 'SCREEN_GPU.sbatch', native.PLAN, HISTORICAL)
    plan = dict(utc=now(), arms=list(ARMS), opencv=cv2.__version__, filter=FILTER, clean_limit=CLEAN_LIMIT,
                checkpoint=source['checkpoint_sha256'], validation=source['validation_indices'],
                scope='Frozen native 5k policy; one current RGB camera filtered per branch; no data fitting',
                decision='Only the predeclared wrist arm is eligible for direct evaluation if both clean MAEs are <=1.03 times native; external is a matched visual control',
                source={str(path): sha(path) for path in files}, CPU_checks=tests(), Plus_data_read=False)
    plan['identity_sha256'] = digest(plan)
    write(PLAN, plan)


def run():
    import torch

    from v6.data import Windows
    from v121_adapter_interpolation.evaluate_gpu import fixture_current
    from v124_future_noise_medoid import screen as native
    from v124_future_noise_medoid.consensus import normalized_actions
    from v136_wrist_local_tracking.probe import fingerprint

    device = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert p['opencv'] == cv2.__version__ and p['CPU_checks'] == tests() and p['filter'] == FILTER
    assert all(sha(path) == value for path, value in p['source'].items())
    source = native.checked()
    assert p['checkpoint'] == source['checkpoint_sha256']
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    rt = native.restore(out / 'runtime', source)
    tracked = tuple(name for name, parameter in rt.model.named_parameters() if parameter.requires_grad)
    assert len(tracked) == 336
    before = fingerprint(rt.model, tracked)
    rt.model.eval().requires_grad_(False)

    with torch.no_grad():
        for fixture in source['clean_replay_fixtures'].values():
            saved = fixture_current(fixture)
            actual = rt.predict_action(saved, fixture['video_seed'])
            assert native.action_sha(actual) == fixture['expected_action_sha256']
        prior = {row['index']: row for row in read(HISTORICAL)['rows']}
        windows = Windows('validation')
        reports = []
        for index in p['validation']:
            sample = windows.get(index)
            assert sample['split'] == 'validation'
            assert sample['key'] == prior[index]['sample'] and sample['episode_index'] == prior[index]['episode_index']
            current = sample['current']
            seed = 900 + index
            rng = torch.get_rng_state(), torch.cuda.get_rng_state()
            opts = {}
            for arm in ARMS:
                start = monotonic()
                obs = observation(current, arm)
                action = rt.predict_action(obs, seed)
                assert action.shape == (8, 7) and np.isfinite(action).all()
                assert rt.model.action_model.routing_trace == list(range(8)) * 4 and rt.model.action_model._memories is None
                normal = normalized_actions(action, rt.adapter.stats)
                full, first_four = native.losses(normal, sample['actions'], sample['action_mask'])
                opts[arm] = dict(full=full, first_four=first_four, elapsed=monotonic()-start,
                                 action_sha256=native.action_sha(action), gripper=action[:, 6].tolist())
            assert torch.equal(rng[0], torch.get_rng_state()) and torch.equal(rng[1], torch.cuda.get_rng_state())
            for field, old in (('full', 'original_full_MAE'), ('first_four', 'original_first_four_MAE')):
                assert abs(opts['native'][field]-prior[index][old]) < 1e-12, (index, field)
            reports.append(dict(index=index, episode=sample['episode_index'], sample=sample['key'], results=opts))
            if len(reports) % 20 == 0:
                write(out / 'progress.json', dict(utc=now(), windows=len(reports)))

    assert len(reports) == 142 and len({row['episode'] for row in reports}) == 71
    assert before == fingerprint(rt.model, tracked) and rt.teacher is None
    metrics = {}
    for arm in ARMS:
        rows = [r['results'][arm] for r in reports]
        anchors = [r['results']['native'] for r in reports]
        metrics[arm] = dict(full=mean(r['full'] for r in rows), first_four=mean(r['first_four'] for r in rows),
                           median_planning_seconds=median(r['elapsed'] for r in rows),
                           changed_actions=sum(r['action_sha256'] != b['action_sha256'] for r, b in zip(rows, anchors)),
                           changed_gripper_chunks=sum(r['gripper'] != b['gripper'] for r, b in zip(rows, anchors)))
    eligible = all(metrics['wrist'][key] <= p['clean_limit'] * metrics['native'][key] for key in ('full', 'first_four'))
    result = dict(utc=now(), job=os.environ['SLURM_JOB_ID'], node=device['NodeList'], plan_sha256=p['identity_sha256'],
                  status='complete_frozen_clean_screen', metrics=metrics, eligible_for_direct_comparison=eligible,
                  native_window_replays=142, native_fixture_replays=2, rows=reports, model_updates=0,
                  weights_unchanged=True, new_rollouts=0, Plus_cases=0)
    write(out / 'completed.json', result)
    print(metrics, eligible, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--freeze', action='store_true')
    cli.add_argument('--test', action='store_true')
    args = cli.parse_args()
    if args.test:
        print(tests())
    elif args.freeze:
        freeze()
    else:
        run()
