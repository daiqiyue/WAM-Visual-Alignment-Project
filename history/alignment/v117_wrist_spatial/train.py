"""Fit the wrist-only objective with the already qualified native training loop."""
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
from v107_action_key_main.helpers import restore_coverage, seconds, select_checkpoint
from v107_action_key_main.train import terminal_old_job
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v114_dino_spatial_relation.train import calibrate, train_step, validate

from .production import ASSETS, BASE, checked_plan, read, reserve
from .runtime import Runtime


def state_record(job, step, phase, **extras):
    write(BASE / 'training_status.json', dict(status='running', GPU_job=job, step=step, phase=phase, **extras))


def checkpoint(out, runtime, opt, data, p, job, step, current, role):
    with storage_snapshot_lock():
        capacity = reserve(p)
        receipt = save(ASSETS / f'GPU_{job}/{role}_{step:05d}.pt.gz', runtime, opt, step,
                       data.coverage_report(), p, include_optimizer=True)
        assert receipt['bytes'] <= p['checkpoint_limit_bytes']
    expected = state(runtime, opt)
    before = runtime.predict_action(current, 81)
    with torch.no_grad():
        next(param for param in runtime.model.parameters() if param.requires_grad).add_(.01)
        next(iter(opt.state.values()))['exp_avg'].add_(.01)
        torch.rand(3, device='cuda')
    load(receipt, runtime, p, opt)
    assert same_values(expected, state(runtime, opt))
    assert np.array_equal(before, runtime.predict_action(current, 81))
    saved = dict(step=step, role=role, receipt=receipt, capacity=capacity, parameter_sha256=fingerprint(runtime.model),
                 parameters_optimizer_RNG_exact=True, physical_actions_exact=True)
    write(out / f'{role}_{step:05d}_receipt.json', saved)
    return saved


def fit(p, job, resume, deadline):
    out = BASE / f'RUN_{job}'
    out.mkdir()
    with storage_snapshot_lock():
        write(out / 'startup_capacity.json', reserve(p))
    state_record(job, 0, 'loading_C0')
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    runtime = Runtime(out / 'runtime')
    assert fingerprint(runtime.model) == p['initial_parameters_sha256']
    opt = optimizer(runtime)
    train, val = Windows('train'), Windows('validation')
    current = val.get(0)['current']
    if resume:
        path = Path(resume).resolve()
        assert path.is_relative_to(BASE) and path.name == 'resource_yield.json'
        prior = read(path)
        assert prior['status'] == 'resource_yielded_full_resume_not_completed'
        assert prior['plan_sha256'] == p['identity_sha256']
        terminal_old_job(prior['GPU_job'])
        cp = prior['resume_checkpoint']
        saved = load(cp['receipt'], runtime, p, opt)
        restore_coverage(train, saved['coverage'])
        assert fingerprint(runtime.model) == cp['parameter_sha256'] and cp['step'] == prior['step'] == saved['step']
        start, calibration = prior['step'], prior['calibration']
        validation, checkpoints = prior['validation'], prior['checkpoints']
        runs = prior['run_dirs'] + [str(out)]
        del saved
    else:
        state_record(job, 0, 'calibrating_matched_clean_windows')
        calibration = calibrate(runtime, p)
        validation = [validate(runtime, val, p['full_validation_indices'], out, 0, 'full')]
        assert fingerprint(runtime.model) == p['initial_parameters_sha256']
        start, checkpoints, runs = 0, [], [str(out)]
    write(out / 'calibration.json', calibration)
    weight = calibration['weight']
    with (out / 'updates.jsonl').open('x', buffering=1) as stream:
        for index in range(start, p['updates']):
            step = index + 1
            tick = time.monotonic()
            row = train_step(runtime, train, index, opt, weight, diagnostic=step == 1 or step in p['save_steps'])
            stream.write(json.dumps(dict(row, seconds=time.monotonic()-tick)) + '\n')
            if step == 1 or step % 100 == 0:
                state_record(job, step, 'training')
                print('PROGRESS_WRIST', step, row['action_loss'], row['spatial_affinity_MSE'], flush=True)
            if step in p['full_validation_steps']:
                state_record(job, step, 'full142_clean_validation')
                point = validate(runtime, val, p['full_validation_indices'], out, step, 'full')
                assert point['mean_action_loss'] <= p['predeclared_action_FM_guard'] * validation[0]['mean_action_loss']
                validation.append(point)
            elif step in p['quick_validation_steps']:
                validation.append(validate(runtime, val, p['quick_validation_indices'], out, step, 'short'))
            if step in p['save_steps']:
                state_record(job, step, 'checkpoint_and_restore')
                checkpoints.append(checkpoint(out, runtime, opt, train, p, job, step, current, 'milestone'))
            if step < p['updates'] and deadline-time.monotonic() < p['runtime_guard_seconds']:
                assert not resume, 'The plan reserves one extra full resume checkpoint'
                cp = checkpoint(out, runtime, opt, train, p, job, step, current, 'resource_resume_only')
                saved = dict(status='resource_yielded_full_resume_not_completed', GPU_job=job, step=step,
                             plan_sha256=p['identity_sha256'], resume_checkpoint=cp, calibration=calibration,
                             validation=validation, checkpoints=checkpoints, run_dirs=runs, new_rollouts=0)
                write(out / 'resource_yield.json', saved)
                write(BASE / 'training_status.json', dict(saved, resume_record=str(out / 'resource_yield.json')))
                return
    coverage = train.coverage_report()
    assert coverage['unique_episodes'] == p['expected_coverage']['episodes']
    assert coverage['unique_windows'] == p['expected_coverage']['windows']
    chosen = select_checkpoint(checkpoints, validation)
    before = runtime.predict_action(current, 81)
    runtime.teacher = None
    assert np.array_equal(before, runtime.predict_action(current, 81))
    assert checked_plan()['identity_sha256'] == p['identity_sha256']
    result = dict(status='finished_wrist_20000_GPU_pending_CPU', GPU_job=job, utc=now(),
                  plan_sha256=p['identity_sha256'], updates=p['updates'], validation=validation, coverage=coverage,
                  initial_parameters_sha256=p['initial_parameters_sha256'], calibration=calibration, run_dirs=runs,
                  checkpoints=checkpoints, selected_checkpoint=chosen, teacher_removal_actions_exact=True, new_rollouts=0)
    path = out / 'completed.json'
    write(path, result)
    write(BASE / 'training_completed.json', dict(result=result, result_path=str(path), result_sha256=sha(path)))
    write(BASE / 'training_status.json', dict(status=result['status'], step=p['updates'], GPU_job=job))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--resume')
    options = parser.parse_args()
    resources = allocation()
    assert_training_allowed()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    deadline = time.monotonic() + seconds(resources['TimeLimit']) - seconds(resources['RunTime'])
    with claim(BASE, 'wrist_training', 0):
        assert not (BASE / 'training_completed.json').exists()
        fit(checked_plan(), os.environ['SLURM_JOB_ID'], options.resume, deadline)
