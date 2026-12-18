"""Fit the qualified weighted wrist target on the matched clean schedule."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import random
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
from v107_action_key_main.helpers import restore_coverage, seconds
from v107_action_key_main.train import terminal_old_job
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v114_dino_spatial_relation.train import calibrate, train_step, validate
from v117_wrist_spatial.production import read

from .production import ASSETS, BASE, PLAN, checked_plan, reserve
from .runtime import Runtime


def checkpoint(runtime, opt, train, current, plan, step, folder, kind):
    job = os.environ['SLURM_JOB_ID']
    with storage_snapshot_lock():
        capacity = reserve(plan)
        receipt = save(ASSETS/f'GPU_{job}/{kind}_{step:05d}.pt.gz', runtime, opt, step,
                       train.coverage_report(), plan, include_optimizer=True)
        assert receipt['bytes'] <= plan['checkpoint_limit_bytes']
    expected = state(runtime, opt)
    before = runtime.predict_action(current, 81)
    with torch.no_grad():
        next(p for p in runtime.model.parameters() if p.requires_grad).add_(.01)
        next(iter(opt.state.values()))['exp_avg'].add_(.01)
        torch.rand(3, device='cuda')
    load(receipt, runtime, plan, opt)
    assert same_values(expected, state(runtime, opt))
    assert np.array_equal(before, runtime.predict_action(current, 81))
    record = dict(role=kind, step=step, receipt=receipt, capacity=capacity, parameter_sha256=fingerprint(runtime.model),
                  exact_optimizer_rng_parameter_restore=True, exact_actions_after_restore=True)
    write(folder/f'{kind}_{step:05d}_receipt.json', record)
    return record


def fit(plan, end, resume, deadline):
    admission = read(BASE/'capacity_admission.json')
    assert admission['capacity']['passed'] and admission['plan_sha256'] == sha(PLAN)
    job = os.environ['SLURM_JOB_ID']
    folder = BASE/f'RUN_{job}'
    folder.mkdir()
    with storage_snapshot_lock():
        write(folder/'startup_capacity.json', reserve(plan))
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    runtime = Runtime(folder/'runtime')
    assert fingerprint(runtime.model) == plan['initial_parameters_sha256']
    opt = optimizer(runtime)
    train, valid = Windows('train'), Windows('validation')
    current = valid.get(0)['current']
    start, resource_resumes, runs = 0, 0, [str(folder)]
    if resume:
        source = Path(resume).resolve()
        assert source.is_relative_to(BASE) and source.name in ('stage_05000.json', 'resource_yield.json')
        previous = read(source)
        terminal_old_job(previous['GPU_job'])
        assert previous['plan_sha256'] == plan['identity_sha256']
        assert previous['status'] in ('completed_stage_pending_CPU', 'resource_yielded_full_resume_not_completed')
        start, calibration, validation = previous['step'], previous['calibration'], previous['validation']
        assert 0 < start < end and (start >= 5000 or end == 5000)
        runs = previous['run_dirs'] + runs
        resource_resumes = previous['resource_resumes']
        record = previous['checkpoint']
        saved = load(record['receipt'], runtime, plan, opt)
        restore_coverage(train, saved['coverage'])
        assert start == record['step'] == saved['step'] and fingerprint(runtime.model) == record['parameter_sha256']
    else:
        assert end == 5000
        calibration = calibrate(runtime, plan)
        validation = [validate(runtime, valid, plan['full_validation_indices'], folder, 0, 'full')]
        assert fingerprint(runtime.model) == plan['initial_parameters_sha256']
    weight = calibration['weight']
    write(folder/'calibration.json', calibration)
    with (folder/'updates.jsonl').open('x', buffering=1) as trace:
        for index in range(start, end):
            step = index+1
            tick = time.monotonic()
            row = train_step(runtime, train, index, opt, weight, diagnostic=step in (1, 5000, 20000))
            trace.write(json.dumps(dict(row, seconds=time.monotonic()-tick))+'\n')
            if step == 1 or step % 100 == 0:
                write(BASE/'training_status.json', dict(status='running', GPU_job=job, step=step, segment_target=end))
                print('PROGRESS_WEIGHTED_WRIST', step, row['action_loss'], row['spatial_affinity_MSE'], flush=True)
            if step in plan['full_validation_steps']:
                validation.append(validate(runtime, valid, plan['full_validation_indices'], folder, step, 'full'))
            elif step in plan['quick_validation_steps']:
                validation.append(validate(runtime, valid, plan['quick_validation_indices'], folder, step, 'short'))
            if step < end and deadline-time.monotonic() < plan['runtime_guard_seconds']:
                assert resource_resumes == 0, 'Only one extra exact resume payload is reserved.'
                resource_resumes = 1
                break
        reached_end = step == end
        role = 'milestone' if reached_end else 'resource_resume_only'
        record = checkpoint(runtime, opt, train, current, plan, step, folder, role)
    before = runtime.predict_action(current, 81)
    runtime.teacher = None
    assert np.array_equal(before, runtime.predict_action(current, 81))
    status = 'completed_stage_pending_CPU' if reached_end else 'resource_yielded_full_resume_not_completed'
    result = dict(status=status, GPU_job=job, step=step, segment_target=end, plan_sha256=plan['identity_sha256'],
                  calibration=calibration, validation=validation, run_dirs=runs, resource_resumes=resource_resumes,
                  coverage=train.coverage_report(), checkpoint=record, teacher_removed_actions_exact=True, new_rollouts=0)
    local = folder/(f'stage_{end:05d}.json' if reached_end else 'resource_yield.json')
    write(local, result)
    if reached_end:
        write(BASE/local.name, result)
    write(BASE/'training_status.json', dict(status=status, GPU_job=job, step=step, result=str(local)))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--until', type=int, choices=(5000, 20000), required=True)
    parser.add_argument('--resume')
    args = parser.parse_args()
    resources = allocation()
    assert_training_allowed()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    deadline = time.monotonic()+seconds(resources['TimeLimit'])-seconds(resources['RunTime'])
    with claim(BASE, 'weighted_wrist_fit', 0):
        assert not (BASE/f'stage_{args.until:05d}.json').exists()
        fit(checked_plan(), args.until, args.resume, deadline)
