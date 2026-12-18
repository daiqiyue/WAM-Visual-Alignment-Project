"""Fit one native C0 spatial arm at the matched 20,000-update budget."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import random
from statistics import median
import time

import numpy as np
import torch

from v6.data import Windows
from v33.common import allocation, now, sha, write
from v34.evaluation_claim import claim
from v34.verify_training import same_values
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load, save
from v98_native_relation_qualification.qualify import state
from v98_native_relation_qualification.runtime import optimizer
from v107_action_key_main.common import assert_training_allowed
from v107_action_key_main.helpers import restore_coverage, seconds, select_checkpoint
from v107_action_key_main.train import terminal_old_job
from v111_scratch_multilayer_head.common import storage_snapshot_lock

from .production import ASSETS, BASE, checked_plan, read, reserve
from .rng_isolation import isolated_rng
from .runtime import Runtime, train_step


def calibrate(rt, plan):
    calibration_data = Windows('train')
    measurements = []
    with isolated_rng():
        for index in plan['calibration_indices']:
            item = calibration_data.get(index)
            assert item['split'] == 'train' and bool(item['future_valid'].all())
            rt.train_mode()
            features, mapping = rt.action_conditioning_pass(item['current'], 100000 + index)
            assert not mapping['GT_future_in_condition']
            targets = rt.teacher.targets(item, calibration_data)
            torch.manual_seed(500000 + index)
            torch.cuda.manual_seed_all(500000 + index)
            action = rt.action_loss(rt.memories(features, item['current']), item)
            auxiliary = rt.auxiliary(features, targets)
            center = features[17]
            action_grad, = torch.autograd.grad(action, center, retain_graph=True)
            spatial_grad, = torch.autograd.grad(auxiliary, center)
            a, b = float(action_grad.float().norm()), float(spatial_grad.float().norm())
            assert np.isfinite(a) and np.isfinite(b) and min(a, b) > 0
            measurements.append(dict(index=index, sample=item['key'], action_H17=a, spatial_H17=b, ratio=a/b))
    weight = plan['desired_H17_ratio'] * median(row['ratio'] for row in measurements)
    assert np.isfinite(weight) and weight > 0
    return dict(weight=weight, windows=measurements, chosen_from_clean_only=True)


@torch.no_grad()
def validate(rt, data, indices, out, step, scope):
    rows = []
    rt.model.eval()
    with isolated_rng():
        for index in indices:
            item = data.get(index)
            assert item['split'] == 'validation'
            features, mapping = rt.action_conditioning_pass(item['current'], 900 + index)
            assert not mapping['GT_future_in_condition']
            torch.manual_seed(900 + index)
            torch.cuda.manual_seed_all(900 + index)
            fm = float(rt.action_loss(rt.memories(features, item['current']), item))
            spatial = float(rt.auxiliary(features, rt.teacher.targets(item, data)))
            assert np.isfinite(fm) and np.isfinite(spatial)
            rows.append(dict(index=index, sample=item['key'], episode_index=item['episode_index'],
                             task_index=item['task_index'], action_FM=fm, spatial_affinity_MSE=spatial))
    path = out / f'validation_{scope}_{step:05d}.json'
    means = dict(mean_action_loss=sum(row['action_FM'] for row in rows)/len(rows),
                 mean_spatial_MSE=sum(row['spatial_affinity_MSE'] for row in rows)/len(rows))
    write(path, dict(step=step, scope=scope, samples=rows, **means))
    return dict(step=step, scope=scope, path=str(path), sha256=sha(path), **means)


def checkpoint(rt, opt, data, plan, step, job, out, current, role):
    with storage_snapshot_lock():
        capacity = reserve(plan)
        path = ASSETS / f'GPU_{job}' / f'{role}_{step:05d}.pt.gz'
        cp = save(path, rt, opt, step, data.coverage_report(), plan, include_optimizer=True)
        assert cp['bytes'] <= plan['checkpoint_limit_bytes']
    expected = state(rt, opt)
    actions = rt.predict_action(current, 81)
    with torch.no_grad():
        next(p for p in rt.model.parameters() if p.requires_grad).add_(.01)
        next(iter(opt.state.values()))['exp_avg'].add_(.01)
        torch.rand(3, device='cuda')
    load(cp, rt, plan, opt)
    assert same_values(expected, state(rt, opt))
    assert np.array_equal(actions, rt.predict_action(current, 81))
    record = dict(step=step, role=role, receipt=cp, capacity=capacity, parameter_sha256=fingerprint(rt.model),
                  parameters_optimizer_RNG_exact=True, physical_actions_exact=True)
    write(out / f'{role}_{step:05d}_receipt.json', record)
    return record


def mark(job, step, phase):
    write(BASE/'training_status.json', dict(status='running', GPU_job=job, step=step, phase=phase))


def run(args, plan, job, deadline):
    out = BASE / f'RUN_{job}'
    out.mkdir()
    with storage_snapshot_lock():
        write(out/'startup_capacity.json', reserve(plan))
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    mark(job, 0, 'loading_C0')
    rt = Runtime(out/'runtime', 'spatial')
    assert fingerprint(rt.model) == plan['initial_parameters_sha256']
    opt = optimizer(rt)
    data, val = Windows('train'), Windows('validation')
    current = val.get(0)['current']
    if args.resume:
        prior_path = Path(args.resume).resolve()
        assert prior_path.is_relative_to(BASE.resolve()) and prior_path.name == 'resource_yield.json'
        prior = read(prior_path)
        assert prior['status'] == 'resource_yielded_full_resume_not_completed'
        assert prior['plan_sha256'] == plan['identity_sha256']
        terminal_old_job(prior['GPU_job'])
        saved = prior['resume_checkpoint']
        metadata = load(saved['receipt'], rt, plan, opt)
        restore_coverage(data, metadata['coverage'])
        del metadata
        assert fingerprint(rt.model) == saved['parameter_sha256']
        start, weights, points, checkpoints = prior['step'], prior['calibration'], prior['validation'], prior['checkpoints']
        directories, guard_used = prior['run_dirs'] + [str(out)], True
    else:
        mark(job, 0, 'calibrating_twenty_clean_windows')
        weights = calibrate(rt, plan)
        marks = tuple(plan['full_validation_indices'])
        points = [validate(rt, val, marks, out, 0, 'full')]
        assert fingerprint(rt.model) == plan['initial_parameters_sha256']
        start, checkpoints, directories, guard_used = 0, [], [str(out)], False
    write(out/'calibration.json', weights)
    weight = weights['weight']
    for index in range(start, plan['updates']):
        tick = time.monotonic()
        row = train_step(rt, data, index, opt, weight, diagnostic=index in (0, 4999, 9999, 14999, 19999))
        row['seconds'] = time.monotonic() - tick
        with (out/'updates.jsonl').open('a') as stream:
            stream.write(json.dumps(row) + '\n')
        step = index + 1
        if step % 100 == 0 or step == 1:
            mark(job, step, 'training')
            print('PROGRESS_SPATIAL', step, row['action_loss'], row['spatial_affinity_MSE'], flush=True)
        if step in plan['full_validation_steps']:
            mark(job, step, 'full142_validation')
            point = validate(rt, val, plan['full_validation_indices'], out, step, 'full')
            assert point['mean_action_loss'] <= plan['predeclared_action_FM_guard'] * points[0]['mean_action_loss']
            points.append(point)
        elif step in plan['quick_validation_steps']:
            points.append(validate(rt, val, plan['quick_validation_indices'], out, step, 'short'))
        if step in plan['save_steps']:
            mark(job, step, 'checkpoint_and_restore')
            checkpoints.append(checkpoint(rt, opt, data, plan, step, job, out, current, 'milestone'))
        if step < plan['updates'] and deadline-time.monotonic() < plan['runtime_guard_seconds']:
            assert not guard_used, 'Single extra checkpoint was reserved; use a longer allocation for a further resume'
            cp = checkpoint(rt, opt, data, plan, step, job, out, current, 'resource_resume_only')
            info = dict(status='resource_yielded_full_resume_not_completed', GPU_job=job, step=step,
                        plan_sha256=plan['identity_sha256'], resume_checkpoint=cp, calibration=weights,
                        validation=points, checkpoints=checkpoints, run_dirs=directories, new_rollouts=0)
            write(out/'resource_yield.json', info)
            write(BASE/'training_status.json', dict(info, resume_record=str(out/'resource_yield.json')))
            return
    coverage = data.coverage_report()
    assert coverage['unique_episodes'] == plan['expected_coverage']['episodes']
    assert coverage['unique_windows'] == plan['expected_coverage']['windows']
    chosen = select_checkpoint(checkpoints, points)
    actions = rt.predict_action(current, 81)
    rt.teacher = None
    assert np.array_equal(actions, rt.predict_action(current, 81))
    checked_plan()
    result = dict(status='finished_spatial_20000_GPU_pending_CPU', GPU_job=job, utc=now(),
                  plan_sha256=plan['identity_sha256'], updates=plan['updates'], validation=points, coverage=coverage,
                  initial_parameters_sha256=plan['initial_parameters_sha256'], calibration=weights, run_dirs=directories,
                  checkpoints=checkpoints, selected_checkpoint=chosen, checkpoint_selection='min full142 clean action FM',
                  teacher_removal_actions_exact=True, new_rollouts=0)
    write(out/'completed.json', result)
    write(BASE/'training_completed.json', dict(result=result, result_path=str(out/'completed.json'),
                                              result_sha256=sha(out/'completed.json')))
    write(BASE/'training_status.json', dict(status=result['status'], step=20000, GPU_job=job))


def main():
    parser = ArgumentParser()
    parser.add_argument('--resume')
    args = parser.parse_args()
    resources = allocation()
    assert_training_allowed()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    deadline = time.monotonic() + seconds(resources['TimeLimit']) - seconds(resources['RunTime'])
    with claim(BASE, 'spatial_training', 0):
        assert not (BASE/'training_completed.json').exists()
        run(args, checked_plan(), os.environ['SLURM_JOB_ID'], deadline)


if __name__ == '__main__':
    main()
