"""Fit the qualified wrist objective on the full matched native update stream."""

from argparse import ArgumentParser
import fcntl
import json
import os
from pathlib import Path

import numpy as np
import torch

from v6.data import Windows
from v33.common import ROOT, SHARED, allocation, digest, now, sha, write
from v34.verify_training import same_values
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load, save
from v98_native_relation_qualification.qualify import state
from v98_native_relation_qualification.runtime import optimizer
from v100_native_relation_evaluation.inference import pinned_model
from v107_action_key_main.common import assert_training_allowed
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v121_adapter_interpolation import evaluation as reference
from v124_future_noise_medoid.screen import checked as native_plan, restore
from v154_wrist_metric_correspondence import storage as geometry_storage

from .qualify import BASE, HISTORICAL, PLAN as SHORT, START, read, update, validate


OUT = BASE / 'production'
PLAN = OUT / 'plan.json'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v156_wrist_message_consistency'
END = 10000


def capacity():
    previous = geometry_storage.capacity()
    old = geometry_storage.BASE / 'production'
    assert read(old / 'admission_status.json')['status'] == 'short_run_not_qualified'
    assert not (old / 'submission.json').exists()
    own = {name: max(0, limit - used_bytes(ASSETS / name)) for name, limit in (
        ('training', geometry_storage.TRAIN_BYTES), ('evaluation', geometry_storage.EVAL_BYTES))}
    projected = previous['projected_bytes'] - sum(previous['remaining'].values()) + sum(own.values())
    return dict(utc=now(), projected_bytes=projected, cap=previous['cap'], own_remaining=own,
                admitted=projected <= previous['cap'], previous=previous,
                inactive_geometry_forecast_replaced=previous['remaining'], old_assets_preserved=True)


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert all(sha(p) == h for p, h in plan['sources'].items()) and plan['clean_only']
    return plan


def freeze(proof):
    raw, short = read(HISTORICAL), read(SHORT)
    assert raw['identity_sha256'] == digest({k: v for k, v in raw.items() if k != 'identity_sha256'})
    assert all(sha(p) == h for p, h in raw['sources'].items()) and raw['training_clean_only']
    assert raw['initial_native_5k_sha256'] == short['base_5k_sha256']
    assert len(raw['rows']) == END - START and raw['rows'][:len(short['train'])] == short['train']
    completed = BASE / f"GPU_{proof['job']}" / 'completed.json'
    assert sha(completed) == proof['receipt_sha256'] and read(completed)['plan'] == short['identity_sha256']
    manifest, protocol = reference.checked()
    assert raw['protocol'] == protocol['identity_sha256']
    disk = capacity()
    write(OUT / 'capacity.json', disk)
    if not disk['admitted']:
        return False
    qualification_trace = completed.with_name('consistent_messages_updates.jsonl')
    assert read(completed)['results']['consistent_messages']['update_sha256'] == sha(qualification_trace)
    paths = (Path(__file__), BASE / 'TRAIN_GPU.sbatch', BASE / 'development.py', BASE / 'DEVELOPMENT_GPU.sbatch',
             HISTORICAL, SHORT, BASE / 'verified.json', completed, qualification_trace, OUT / 'capacity.json', reference.MANIFEST)
    sources = {str(ROOT / p): h for p, h in short['sources'].items()}
    sources.update({str(p): sha(p) for p in paths})
    plan = dict(utc=now(), sources=sources, clean_only=True, start=START, end=END, weight=proof['weight'],
                base=short['base_5k_sha256'], native_10k=raw['control'], validation=short['validation'],
                qualified_trace=str(qualification_trace),
                milestones=[7500, END], protocol=raw['protocol'], cases=manifest['case_ids'])
    plan['identity_sha256'] = digest(plan)
    write(PLAN, plan)
    return True


def admit():
    assert_training_allowed()
    OUT.mkdir(exist_ok=True)
    with (OUT / 'admit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (OUT / 'submission.json').exists()
        jobs, proof = read(BASE / 'submission.json'), read(BASE / 'verified.json')
        assert proof['job'] == jobs['GPU'] and observe(jobs['CPU']) == ('COMPLETED', '0:0')
        if not proof['qualified_offline']:
            write(OUT / 'admission_status.json', dict(utc=now(), status='short_run_not_qualified'))
            return
        with storage_snapshot_lock():
            if not freeze(proof):
                write(OUT / 'admission_status.json', dict(utc=now(), status='shared_capacity_not_admitted'))
                return
        job = submit([str(BASE / 'TRAIN_GPU.sbatch')])
        assert job
        write(OUT / 'submission.json', dict(utc=now(), training_job=job, plan=checked()['identity_sha256']))


def fit():
    device = allocation()
    assert_training_allowed()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan = checked()
    job = os.environ['SLURM_JOB_ID']
    out = OUT / f'GPU_{job}'
    out.mkdir()
    rt = restore(out / 'runtime', native_plan())
    base, cp = pinned_model('none')
    assert cp['sha256'] == plan['base'] and rt.teacher is None
    opt = optimizer(rt)
    assert load(cp['receipt'], rt, base, opt)['step'] == START
    display = Windows('train')
    schedule = read(HISTORICAL)['rows']
    qualified = [json.loads(line) for line in Path(plan['qualified_trace']).read_text().splitlines()]
    assert len(qualified) == 128
    log = out / 'updates.jsonl'
    influence = None
    with log.open('x', buffering=1) as stream:
        for row in schedule:
            actual = update(rt, opt, display, row, plan['weight'], influence is None)
            influence = influence or actual['evidence']
            stream.write(json.dumps(actual) + '\n')
            step = actual['step']
            if step - START <= len(qualified):
                previous = qualified[step - START - 1]
                assert all(actual[key] == previous[key] for key in ('key', 'action', 'video', 'auxiliary')), step
            if step == START + 1 or step % 100 == 0:
                print('WRIST_MESSAGE_FULL_UPDATES', step, flush=True)
            if step in plan['milestones']:
                write(out / f'validation_{step}.json', validate(rt, plan['validation']))
    coverage = display.coverage_report()
    assert coverage['unique_episodes'] == 308 and coverage['split'] == 'train'
    assert influence['video_lora_gradient'] > 0 and influence['original_action_noise_and_time_exact']
    with storage_snapshot_lock():
        disk = capacity()
        write(out / 'capacity_at_save.json', disk)
        assert disk['admitted']
        checkpoint = save(ASSETS / 'training' / f'GPU_{job}' / 'checkpoint_10000.pt.gz', rt, opt, END, coverage, plan)
        assert checkpoint['bytes'] <= geometry_storage.TRAIN_BYTES
    fixture = Windows('validation').get(0)['current']
    actions = rt.predict_action(fixture, 7)
    before = state(rt, opt)
    with torch.no_grad():
        next(p for p in rt.model.parameters() if p.requires_grad).add_(.01)
        next(iter(opt.state.values()))['exp_avg'].add_(.02)
        torch.rand(3, device='cuda')
    assert load(checkpoint, rt, plan, opt)['step'] == END
    assert same_values(state(rt, opt), before) and np.array_equal(actions, rt.predict_action(fixture, 7))
    assert len(rt.model.action_model.routing_trace) == 32
    path = out / f'validation_{END}.json'
    selected = dict(step=END, receipt=checkpoint, fingerprint=fingerprint(rt.model), full_restore_exact=True,
                    validation=str(path), validation_sha256=sha(path))
    write(out / 'completed.json', dict(utc=now(), job=job, node=device['NodeList'], plan=plan['identity_sha256'],
          coverage=coverage, new_updates=len(schedule), new_rollouts=0, plus_training_access=False,
          gradient=influence, selected=selected, updates_sha256=sha(log)))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    admit() if parser.parse_args().admit else fit()
