"""Resume the saved 7,500-step state after the source-alias restore error."""

from argparse import ArgumentParser
import fcntl
import json
import os
from pathlib import Path
import random
import re
import time

import numpy as np
import torch

from v6.data import Windows
from v33.common import ROOT, allocation, now, sha, write
from v34.evaluation_claim import claim
from v34.verify_training import same_values
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import decompress, load, stream_sha
from v98_native_relation_qualification.qualify import state
from v98_native_relation_qualification.runtime import optimizer
from v107_action_key_main.common import assert_training_allowed
from v107_action_key_main.helpers import restore_coverage
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v114_dino_spatial_relation.train import validate
from v121_adapter_interpolation.evaluation import LIVE

from .probe import BASE, Runtime, VIDEO, read
from .production import TRAIN, asset_root, checked, verify_result
from .train_production import verify_saved
from .update_trial import update


ARMS = {'norm_only': '7190738', 'action_protected': '7190739'}
RESUME = 7500


def native_aliases(p):
    alias = read(TRAIN / 'checkpoint_source_aliases.json')
    assert alias['expected_plan_sha256'] == p['identity_sha256']
    for entry in alias['aliases']:
        source = Path(entry['path'])
        assert source.is_symlink() and source.resolve() == Path(entry['target'])
        assert sha(source) == entry['sha256'] == p['sources'][source.name]


def validate_before_resume(arm, p):
    old_job = ARMS[arm]
    assert observe(old_job) == ('FAILED', '1:0')
    error = BASE / f'fit-{old_job}.log'
    message = error.read_text()
    assert f"No such file or directory: '{ROOT}/production.py'" in message
    original = TRAIN / f'GPU_{old_job}'
    prior_log = original / 'updates.jsonl'
    rows = [json.loads(line) for line in prior_log.read_text().splitlines()]
    assert [r['index'] for r in rows] == list(range(p['start'], RESUME))
    data = Windows('train')
    for index, row in enumerate(rows, p['start']):
        spec = data.spec(index)
        assert row['sample'] == f"episode{spec['episode_index']}:frame{spec['frame']}"
    checkpoint = asset_root(arm) / 'training' / f'GPU_{old_job}' / f'step_{RESUME:05d}.pt.gz'
    with checkpoint.open('rb') as stream:
        raw = decompress(stream)
    inner_sha = stream_sha(raw)
    payload = torch.load(raw, map_location='cpu', weights_only=False)
    assert payload['step'] == RESUME and payload['plan_sha256'] == p['identity_sha256']
    assert payload['sources'] == p['sources'] and payload['exact_training_resume_available']
    assert payload['coverage']['unique_episodes'] == 308 and payload['coverage']['split'] == 'train'
    assert set(r['sample'] for r in rows).issubset(payload['coverage']['windows'])
    assert len(payload['parameters']) == 336 and all(t.dtype == torch.float32 and torch.isfinite(t).all() for t in payload['parameters'].values())
    states = payload['optimizer']['state'].values()
    assert len(states) == 336 and {int(s['step']) for s in states} == {RESUME}
    assert all(s['exp_avg'].dtype == torch.float32 and s['exp_avg_sq'].dtype == torch.float32 for s in states)
    assert payload['rng']
    del payload
    points = []
    for step in (5000, 6000, 7000, 7500):
        scope = 'full' if step in (5000, 7500) else 'short'
        path = original / f'validation_{scope}_{step:05d}.json'
        value = read(path)
        assert [r['index'] for r in value['samples']] == p[f'{scope}_validation_indices']
        points.append(dict(step=step,scope=scope,path=str(path),sha256=sha(path),
                           mean_action_loss=value['mean_action_loss'],mean_spatial_MSE=value['mean_spatial_MSE']))
    receipt = dict(path=str(checkpoint), bytes=checkpoint.stat().st_size, sha256=sha(checkpoint),
                   format='gzip_of_original_torch_serialization', uncompressed_bytes=raw.getbuffer().nbytes,
                   uncompressed_sha256=inner_sha, exact_training_resume_available=True, tensor_or_optimizer_precision_changed=False)
    return dict(utc=now(), arm=arm, original_job=old_job, failure_log=str(error), failure_log_sha256=sha(error),
                old_trace=str(prior_log), old_trace_sha256=sha(prior_log), restore_step=RESUME,
                plan_sha256=p['identity_sha256'], points=points, checkpoint=receipt, retained_prefix_updates=len(rows))


def run(arm):
    dev = allocation()
    assert_training_allowed()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    native_aliases(p)
    prior = read(TRAIN / f'{arm}_recovery_07500.json')
    assert prior['plan_sha256'] == p['identity_sha256'] and prior['arm'] == arm
    assert sha(prior['old_trace']) == prior['old_trace_sha256'] and sha(prior['failure_log']) == prior['failure_log_sha256']
    job = os.environ['SLURM_JOB_ID']
    out = TRAIN / f'GPU_{job}'
    out.mkdir()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    rt = Runtime(out / 'runtime', 'spatial')
    opt = optimizer(rt)
    train, val = Windows('train'), Windows('validation')
    snapshot = load(prior['checkpoint'], rt, p, opt)
    assert snapshot['step'] == RESUME
    restore_coverage(train, snapshot['coverage'])
    before = state(rt, opt)
    assert same_values(before['parameters'], snapshot['parameters']) and same_values(before['optimizer'], snapshot['optimizer'])
    del snapshot
    current = val.get(0)['current']
    action = rt.predict_action(current, 81)
    replay = validate(rt, val, p['full_validation_indices'], out, RESUME, 'recovered_full')
    oldpoint = prior['points'][-1]
    assert sha(oldpoint['path']) == oldpoint['sha256']
    a, b = read(oldpoint['path'])['samples'], read(replay['path'])['samples']
    assert [(r['index'], r['sample'], r['episode_index']) for r in a] == [(r['index'], r['sample'], r['episode_index']) for r in b]
    for field in ('action_FM', 'spatial_affinity_MSE'):
        assert np.allclose([x[field] for x in a], [x[field] for x in b], rtol=2e-3, atol=1e-5)
    load(prior['checkpoint'], rt, p, opt)
    assert same_values(before, state(rt, opt)) and np.array_equal(action, rt.predict_action(current, 81))
    del before
    existing = dict(step=RESUME, receipt=prior['checkpoint'], parameter_sha256=fingerprint(rt.model),
                    validation=oldpoint, optimizer_RNG_restore_exact=True, action_restore_exact=True, cold_recovery=True)
    write(out / 'recovery_verified.json', dict(utc=now(), resume=existing, last_original_update=RESUME, original_job=prior['original_job']))
    named = [(n, t) for n, t in rt.model.named_parameters() if t.requires_grad]
    parameters = [q for _, q in named]
    shared = tuple(i for i, (n, _) in enumerate(named) if n.startswith(VIDEO) and int(re.search(r'transformer_blocks\.(\d+)', n)[1]) <= 17)
    assert len(parameters) == 336 and len(shared) == 144
    trace = out / 'updates.jsonl'
    trace.write_bytes(Path(prior['old_trace']).read_bytes())
    validation, points = list(prior['points']), [existing]
    with trace.open('a', buffering=1) as stream:
        for index in range(RESUME, p['target']):
            tick = time.monotonic()
            result = update(rt, train, index, opt, arm, parameters, shared, p['clip_teacher_weight'], p['relative_norm_cap'])
            stream.write(json.dumps(dict(result, seconds=time.monotonic()-tick))+'\n')
            step = index+1
            if step == RESUME+1 or step % 100 == 0:
                write(out/'progress.json', dict(utc=now(), arm=arm, step=step, plan_sha256=p['identity_sha256']))
                print('RECOVERED_PROTECTED_UPDATE', arm, step, result['action_FM'], flush=True)
            if step in p['save_steps']:
                metrics = validate(rt, val, p['full_validation_indices'], out, step, 'full')
                validation.append(metrics)
                points.append(verify_saved(out, p, arm, rt, opt, train, current, metrics, job))
            elif step % 1000 == 0:
                validation.append(validate(rt, val, p['short_validation_indices'], out, step, 'short'))
    action = rt.predict_action(current, 81)
    rt.teacher = None
    assert np.array_equal(action, rt.predict_action(current, 81))
    selected = min(points, key=lambda point: (point['validation']['mean_action_loss'], point['step']))
    write(out/'completed.json', dict(utc=now(), status='retained_full_clean_updates', GPU_job=job, node=dev['NodeList'], arm=arm,
          plan_sha256=p['identity_sha256'], step=p['target'], start=p['start'], retained_new_updates=p['target']-p['start'],
          initial_2500_from=prior['original_job'], new_updates_this_job=p['target']-RESUME,
          teacher_removed_action_exact=True, checkpoints=points, selected=selected, validation=validation,
          updates_trace=str(trace), updates_trace_sha256=sha(trace), coverage=train.coverage_report(), new_rollouts=0))


def dispatch():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    p = checked()
    native_aliases(p)
    file = TRAIN / 'recovery_dispatch.json'
    d = read(file) if file.exists() else dict(jobs={})
    while True:
        for arm, failed in ARMS.items():
            current = d['jobs'].get(arm)
            if (TRAIN / f'{arm}_verified.json').exists():
                continue
            if current is not None:
                state, code = observe(current)
                if (state, code) == ('COMPLETED', '0:0'):
                    verify_result(arm, current, p)
                elif state not in LIVE:
                    raise RuntimeError((arm, current, state, code))
                continue
            original = observe(failed)
            if original in (('COMPLETED', '0:0'),) or original[0] in LIVE:
                continue
            saved = TRAIN / f'{arm}_recovery_07500.json'
            if not saved.exists():
                write(saved, validate_before_resume(arm, p))
            new = submit(['--time-min=01:50:00', str(BASE / 'RECOVER_GPU.sbatch'), arm])
            if new is not None:
                d['jobs'][arm] = new
                d.update(utc=now(), status='checkpoint_recovery_submitted', CPU_job=os.environ['SLURM_JOB_ID'])
                write(file, d)
                print('7500_STEP_EXACT_RECOVERY_SUBMITTED', arm, new, flush=True)
        if all((TRAIN/f'{arm}_verified.json').exists() for arm in ARMS):
            write(file, dict(d, utc=now(), status='both_original_training_arms_verified'))
            return
        time.sleep(25)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--arm', choices=tuple(ARMS))
    args = parser.parse_args()
    if args.arm is None:
        with (TRAIN / 'checkpoint_recovery.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            dispatch()
    else:
        with claim(TRAIN, args.arm, 0):
            run(args.arm)
