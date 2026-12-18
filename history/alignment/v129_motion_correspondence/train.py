"""Scale the verified wrist correspondence objective to the complete clean schedule."""

from argparse import ArgumentParser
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
from v110_key_selected_evaluation.dispatch_ood import observe
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v121_adapter_interpolation import evaluation as reference

from .capacity import MODEL_AND_RECOVERY_BYTES, forecast
from .mine import PLAN as DATA
from .qualify import BASE, PLAN as QUALIFICATION, START, STEPS, read, update, validate


OUT = BASE / 'production'
PLAN = OUT / 'plan.json'
DEST = SHARED / 'assets/cosmos_visual_alignment/v129_motion_correspondence'
LAST = 10_000


def freeze():
    assert not PLAN.exists()
    proof = BASE / 'qualification_verified.json'
    result = read(proof)
    assert observe(str(result['job'])) == ('COMPLETED', '0:0')
    assert result['history']['checked_updates'] == result['history']['exact_action'] == result['history']['exact_video'] == STEPS
    start = result['matched_control']['metrics']
    candidate = result['aligned']['metrics']
    assert candidate['action_MAE'] <= 1.05 * start['action_MAE'], 'Held-out clean action MAE exceeds the engineering tolerance'
    assert candidate['margin'] > start['margin'] or result['improved_margin_windows'] > result['window_count'] / 2
    actual = BASE / f"GPU_{result['job']}/completed.json"
    assert sha(actual) == result['source_sha256'] and read(actual)['training_correspondences'] >= 32
    cap = BASE / 'resource_forecast.json'
    budget = read(cap)
    assert budget['could_admit'] and budget['new_reserved_bytes'] >= 1_100_000_000
    source, protocol = reference.checked()
    qualification = read(QUALIFICATION)
    data = read(DATA)
    assert data['clean_only'] and data['train']['anchor_episodes'] == 308 and data['validation']['anchor_episodes'] == 71
    native = ROOT / 'alignment/v107_action_key_main'
    stored = read(native / 'none_completed.json')
    assert sha(stored['result']) == stored['sha256']
    old = read(stored['result'])
    control = next(r for r in old['checkpoints'] if r['step'] == LAST)
    assert sha(control['receipt']['path']) == control['receipt']['sha256'] and control['roundtrip']['physical_actions_exact']
    files = (Path(__file__), BASE / 'TRAIN_GPU.sbatch', BASE / 'qualify.py', DATA, QUALIFICATION, proof, actual, cap,
             BASE / 'capacity.py', ROOT / 'dataset_split_v3.json', reference.MANIFEST, native / 'plan.json')
    plan = dict(utc=now(), model=qualification['native_source'], clean_train_only=True,
                start=START, target=LAST, weight=read(actual)['calibrated_weight'], support_sha256=sha(DATA),
                sources={str(x): sha(x) for x in files}, control=control,
                selection='the fixed cumulative 10k ending point for both arms', protocol_sha256=protocol['identity_sha256'],
                case_ids=source['case_ids'], planned_training_and_eval_bytes=budget['new_reserved_bytes'])
    plan['identity_sha256'] = digest(plan)
    write(PLAN, plan)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(f) == h for f, h in p['sources'].items()) and p['clean_train_only']
    return p


def fit():
    info = allocation()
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
    base_plan, cp = pinned_model('none')
    assert cp['sha256'] == p['model']
    rt = Runtime(out / 'runtime', 'none', inference=True)
    opt = optimizer(rt)
    resume = load(cp['receipt'], rt, base_plan, opt)
    assert resume['step'] == p['start'] == START and resume['coverage']['split'] == 'train'
    del resume
    data, val = Windows('train'), Windows('validation')
    corpus = read(DATA)
    matches = {r['index']: r for r in corpus['records']}
    val_plan = dict(validation=corpus['validation_records'])
    results = {}
    with (out / 'updates.jsonl').open('x', buffering=1) as stream:
        for i in range(START, LAST):
            start = time.monotonic()
            row = update(rt, data, i, matches.get(i), opt, p['weight'], probe=i==START)
            stream.write(json.dumps(dict(row, elapsed=time.monotonic()-start)) + '\n')
            step = i + 1
            if step == START + 1 or step % 100 == 0:
                write(out / 'progress.json', dict(utc=now(), job=job, step=step, actual_plus_reads=0))
                print('FULL_MOTION_CORRESPONDENCE', step, row['action_FM'], row['contrast'], flush=True)
            if step in (7500, LAST):
                point = validate(rt, val, val_plan)
                assert len(point['rows']) == len(corpus['validation_records'])
                dest = out / f'holdout_{step:05d}.json'
                write(dest, point)
                results[step] = dict(file=str(dest), sha256=sha(dest), metrics=point['metrics'])
    train_coverage = data.coverage_report()
    assert train_coverage['unique_episodes'] == 308 and train_coverage['split'] == 'train'
    with storage_snapshot_lock():
        estimate = forecast(lock=False, write_artifact=False)
        assert estimate['could_admit']
        filename = DEST / 'training' / f'GPU_{job}' / 'step_10000.pt.gz'
        receipt = save(filename, rt, opt, LAST, train_coverage, p, include_optimizer=True)
        assert receipt['bytes'] <= MODEL_AND_RECOVERY_BYTES
    original = state(rt, opt)
    current = val.get(0)['current']
    physical = rt.predict_action(current, 7)
    with torch.no_grad():
        next(weight for weight in rt.model.parameters() if weight.requires_grad).add_(.01)
        next(iter(opt.state.values()))['exp_avg'].add_(.01)
        torch.rand(3, device='cuda')
    load(receipt, rt, p, opt)
    assert same_values(original, state(rt, opt)) and np.array_equal(physical, rt.predict_action(current, 7))
    assert len(rt.model.action_model.routing_trace) == 32 and rt.teacher is None
    write(out / 'completed.json', dict(utc=now(), status='verified_full_wrist_correspondence_training', job=job, node=info['NodeList'],
          plan_sha256=p['identity_sha256'], checkpoint=receipt, native_runtime_fingerprint=fingerprint(rt.model),
          steps=5000, train_coverage=train_coverage, validation=results, no_Plus_frames=True,
          exact_parameters_optimizer_rng_and_actions=True, no_inference_teacher_or_head=True))


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('--freeze', action='store_true')
    freeze() if cli.parse_args().freeze else fit()
