"""Train on the full clean split after the paired GPU qualification passes."""

from argparse import ArgumentParser
import fcntl
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from v6.data import Windows
from v33.common import ROOT, SHARED, allocation, digest, now, sha, write
from v34.verify_training import same_values
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load, save
from v98_native_relation_qualification.qualify import state
from v98_native_relation_qualification.runtime import Runtime, optimizer
from v100_native_relation_evaluation.inference import pinned_model
from v107_action_key_main.common import assert_training_allowed
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v121_adapter_interpolation import evaluation as reference
from v123_action_protected_alignment.production import measure as existing_measure
from v124_future_noise_medoid.development import ASSETS as MEDOID, LIMIT as MEDOID_LIMIT

from .qualify import ARMS, BASE, PLAN as SMOKE_PLAN, START, STEPS, WEIGHT, checked as smoke_checked, read, update, validate


OUT = BASE / 'production'
PLAN = OUT / 'plan.json'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v126_future_noise_consistency'
LAST = 10_000
CHECKPOINT_STEPS = (7500, 10000)
TRAIN_BYTES = 255_000_000
EVAL_BYTES = 475_000_000
SINGLE_CHECKPOINT_BYTES = 110_000_000


def capacity():
    previous = existing_measure()
    medoid = max(0, MEDOID_LIMIT - used_bytes(MEDOID))
    future = {arm: dict(train=max(0, TRAIN_BYTES - used_bytes(ASSETS / arm / 'train')),
                        evaluation=max(0, EVAL_BYTES - used_bytes(ASSETS / arm / 'evaluation'))) for arm in ARMS}
    total = previous['projected_bytes'] + medoid + sum(sum(x.values()) for x in future.values())
    return dict(utc=now(), prior=previous, medoid=medoid, ours=future, projected_bytes=total,
                cap=reference.CAP, admitted=total <= reference.CAP)


def verify_smoke():
    s = read(BASE / 'submission.json')
    job = s['stdout'].split(';')[0]
    observed = observe(job)
    if observed[0] in reference.LIVE:
        return None
    assert observed == ('COMPLETED', '0:0'), (job, observed)
    p = smoke_checked()
    path = BASE / f'GPU_{job}/completed.json'
    report = read(path)
    assert report['status'] == 'completed_actual_matched_clean_smoke'
    assert report['plan_sha256'] == s['plan_sha256'] == p['identity_sha256']
    assert report['no_persistent_checkpoint'] and report['new_Plus_rollouts'] == 0
    assert all(report['proof'].values())
    arms = report['arm_results']
    for arm in ARMS:
        a = arms[arm]
        assert a['exact_transient_parameter_optimizer_RNG_and_action_restore']
        assert [r['index'] for r in a['updates']] == p['train_indices'] and len(a['updates']) == STEPS
        assert [r['index'] for r in a['final_validation']['rows']] == p['validation_indices']
    assert arms['matched_fm']['initial_parameter_sha256'] == arms['consistency']['initial_parameter_sha256']
    assert arms['consistency']['updates'][0]['proof']['aux_to_video_LoRA_norm'] > 0
    assert [r['sample'] for r in arms['matched_fm']['updates']] == [r['sample'] for r in arms['consistency']['updates']]
    initial, fm, aligned = report['initial_validation']['metrics'], *(report['metrics'][a] for a in ARMS)
    clean_mae_ok = aligned['native_sample_MAE'] <= 1.05 * min(initial['native_sample_MAE'], fm['native_sample_MAE'])
    clean_fm_ok = aligned['native_action_FM'] <= 1.10 * fm['native_action_FM']
    return dict(utc=now(), job=job, report=str(path), sha256=sha(path), initial=initial, control=fm, aligned=aligned,
                passed=clean_mae_ok and clean_fm_ok, qualification_only=True,
                thresholds='native clean MAE at most +5% vs both initial/control; native clean action FM at most +10% vs control; no Plus input or results')


def freeze(qualification, cap):
    assert qualification['passed'] and cap['admitted'] and not PLAN.exists()
    p = smoke_checked()
    manifest, protocol = reference.checked()
    assert manifest['historical_native_sha256'] == p['checkpoint_sha256']
    sources = [Path(__file__), BASE / 'qualify.py', BASE / 'TRAIN_GPU.sbatch', SMOKE_PLAN,
               ROOT / 'alignment/src/runtime.py', ROOT / 'dataset_split_v3.json']
    spec = dict(utc=now(), qualification=qualification, admission=cap, native_start=p['checkpoint_sha256'],
                train_split='clean_LIBERO10_train', start=START, last=LAST, checkpoint_steps=list(CHECKPOINT_STEPS),
                clean_validation=p['validation_indices_full'], arms=list(ARMS), auxiliary_weight=WEIGHT,
                development_eval_protocol=protocol['identity_sha256'], development_eval_cases=manifest['case_ids'],
                selection='minimum native single-draw FM of two independently evaluated full 142-window clean checkpoints',
                sources={str(path): sha(path) for path in sources})
    spec['identity_sha256'] = digest(spec)
    write(PLAN, spec)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert p['train_split'] == 'clean_LIBERO10_train' and p['admission']['admitted']
    assert all(sha(f) == value for f, value in p['sources'].items())
    return p


def fit(arm):
    device = allocation()
    assert_training_allowed()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    job = os.environ['SLURM_JOB_ID']
    out = OUT / f'GPU_{job}'
    out.mkdir()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    original, cp = pinned_model('none')
    assert cp['sha256'] == p['native_start']
    rt = Runtime(out / 'runtime', 'none', inference=True)
    opt = optimizer(rt)
    restored = load(cp['receipt'], rt, original, opt)
    assert restored['step'] == START and rt.teacher is None
    del restored
    train, val = Windows('train'), Windows('validation')
    current = val.get(0)['current']
    weight = p['auxiliary_weight'] if arm == 'consistency' else 0.
    points = []
    with (out / 'updates.jsonl').open('x', buffering=1) as f:
        for i in range(START, LAST):
            stamp = time.monotonic()
            r = update(rt, opt, train, i, weight)
            f.write(json.dumps(dict(r, seconds=time.monotonic() - stamp)) + '\n')
            step = i + 1
            if step == START + 1 or step % 100 == 0:
                write(out / 'progress.json', dict(utc=now(), arm=arm, step=step, job=job))
                print('CLEAN_FUTURE_CONSISTENCY_TRAIN', arm, step, r['action_FM'], r['paired_velocity_MSE'], flush=True)
            if step in CHECKPOINT_STEPS:
                val_result = validate(rt, val, p['clean_validation'])
                assert len(val_result['rows']) == 142 and len({x['episode_index'] for x in val_result['rows']}) == 71
                validation = out / f'validation_{step}.json'
                write(validation, val_result)
                filename = ASSETS / arm / 'train' / f'GPU_{job}' / f'step_{step}.pt.gz'
                with storage_snapshot_lock():
                    current_capacity = capacity()
                    assert current_capacity['admitted'] and current_capacity['ours'][arm]['train'] >= SINGLE_CHECKPOINT_BYTES
                    receipt = save(filename, rt, opt, step, train.coverage_report(), p, include_optimizer=True)
                    assert receipt['bytes'] <= SINGLE_CHECKPOINT_BYTES
                before = state(rt, opt)
                physical = rt.predict_action(current, 7)
                with torch.no_grad():
                    next(t for t in rt.model.parameters() if t.requires_grad).add_(.01)
                    next(iter(opt.state.values()))['exp_avg'].add_(.01)
                    torch.rand(3, device='cuda')
                load(receipt, rt, p, opt)
                assert same_values(before, state(rt, opt)) and np.array_equal(physical, rt.predict_action(current, 7))
                point = dict(step=step, receipt=receipt, validation=str(validation), validation_sha256=sha(validation),
                             metrics=val_result['metrics'], fingerprint=fingerprint(rt.model), exact_restore=True)
                points.append(point)
                write(out / f'checkpoint_{step}.json', point)
    coverage = train.coverage_report()
    assert coverage['unique_episodes'] == len(train.episodes) == 308
    selected = min(points, key=lambda x: (x['metrics']['native_action_FM'], x['step']))
    write(out / 'completed.json', dict(utc=now(), status='completed_clean_full_training', job=job, arm=arm,
          plan_sha256=p['identity_sha256'], retained_updates=LAST - START, coverage=coverage,
          selected=selected, checkpoints=points, training_log_sha256=sha(out / 'updates.jsonl'), Plus_rollouts=0))


def dispatch():
    assert_training_allowed()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        file = OUT / 'dispatch.json'
        status = read(file) if file.is_file() else dict(jobs={})

        def commit(label):
            status.update(utc=now(), status=label, CPU_job=os.environ['SLURM_JOB_ID'])
            write(file, status)

        while not PLAN.exists():
            proof = verify_smoke()
            if proof is None:
                commit('waiting_for_actual_qualification')
                time.sleep(25)
                continue
            write(OUT / 'qualification.json', proof)
            if not proof['passed']:
                commit('clean_qualification_gate_not_passed')
                return
            with storage_snapshot_lock():
                cap = capacity()
                write(OUT / 'capacity.json', cap)
                if not cap['admitted']:
                    commit('shared_capacity_not_admitted')
                    return
                freeze(proof, cap)
        p = checked()
        while len(status['jobs']) < len(ARMS):
            for arm in ARMS:
                if arm in status['jobs']:
                    continue
                job = submit(['--time-min=04:00:00', str(BASE / 'TRAIN_GPU.sbatch'), arm])
                if job:
                    status['jobs'][arm] = job
                    status['plan_sha256'] = p['identity_sha256']
                    commit('submitted_clean_training')
            if len(status['jobs']) < len(ARMS):
                commit('waiting_for_PACE_submit_slot')
                time.sleep(25)
        commit('both_clean_arms_submitted')


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('--arm', choices=ARMS)
    args = cli.parse_args()
    dispatch() if args.arm is None else fit(args.arm)
