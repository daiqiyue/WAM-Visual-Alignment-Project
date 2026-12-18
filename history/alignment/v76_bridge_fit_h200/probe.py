"""One-factor bridge-LR fit check, independent C0 starts, unchanged native policy."""
import copy
import gc
import json
import os
import random
import statistics
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from v33.common import ROOT, SHARED, digest, now, sha, write
from v34 import safe_storage
from v6.checkpoint import rng, restore_rng, save
from v6.data import Windows
from v6.readout import tensor_digest
from v67_arps.utils import fingerprint, restore_test, snapshot
from v72_native_anchor.core import Runtime
from v72_native_anchor.main_validation import validate as heldout_validation
from v72_native_anchor.qualify import native_parity, deployed_parity
from v72_native_anchor.update import update

BASE = ROOT / 'alignment/v76_bridge_fit_h200'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v76_bridge_fit_h200'


def allocation():
    job = os.environ['SLURM_JOB_ID']
    raw = subprocess.check_output(['scontrol', 'show', 'job', '-o', job], text=True)
    fields = dict(v.split('=', 1) for v in raw.split() if '=' in v)
    assert (fields['Account'], fields['Partition'], fields['QOS']) == ('ece', 'coe-gpu', 'coe-ice')
    assert torch.cuda.device_count() == 1 and 'H200' in torch.cuda.get_device_name(0)
    assert torch.cuda.is_bf16_supported()
    return dict(job=job, hardware=torch.cuda.get_device_name(0), scheduler=raw)


def seed():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)


def optimizer(runtime, bridge_lr):
    bridge, rest, groups = [], [], {}
    for name, parameter in runtime.model.named_parameters():
        if not parameter.requires_grad:
            continue
        assert parameter.dtype == torch.float32
        if name.startswith('action_model.bridge.'):
            bridge.append(parameter)
            groups[name] = 'bridge'
        else:
            assert 'lora_A' in name or 'lora_B' in name, name
            rest.append(parameter)
            groups[name] = 'pretrained_lora'
    assert len(bridge) == 48 and len(bridge) + len(rest) == 336
    opt = torch.optim.AdamW([
        dict(params=rest, lr=1e-5, name='pretrained_video_action_lora'),
        dict(params=bridge, lr=bridge_lr, name='new_bridge')],
        betas=(.9, .95), weight_decay=1e-8)
    return opt, groups


@torch.no_grad()
def fit_validation(runtime, data, p):
    before = rng()
    runtime.model.eval()
    rows = []
    try:
        for index in p['train_indices']:
            item = data.get(index)
            for noise in p['fit_check_noise_seeds']:
                targets = runtime.teacher.targets(item, data)
                features, _ = runtime.action_conditioning_pass(item['current'], noise + index)
                torch.manual_seed(noise + index + 1)
                torch.cuda.manual_seed_all(noise + index + 1)
                action, auxiliary, details, _ = runtime.action_and_representation(features, item, targets)
                rows.append(dict(index=index, sample=item['key'], noise_seed=noise + index,
                                 action_loss=float(action), representation_loss=float(auxiliary),
                                 teacher_readouts=details))
    finally:
        restore_rng(before)
    return dict(samples=rows, unique_windows=len({r['sample'] for r in rows}),
        unique_episodes=len({r['sample'].split(':')[0] for r in rows}),
        noise_measurements=len(rows), mean_action_loss=statistics.mean(r['action_loss'] for r in rows),
        mean_representation_loss=statistics.mean(r['representation_loss'] for r in rows),
        scope='Repeated training windows with prelocked new noise, not independent validation episodes.')


def main():
    resources = allocation()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = json.loads((BASE / 'plan.json').read_text())
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    for relative, expected in p['sources'].items():
        assert sha(ROOT / relative) == expected, relative
    out = ASSETS / 'attempt0'
    assert not out.exists(), 'No automatic retry; preserve failed attempts.'
    safe_storage.BASE = BASE
    safe_storage.storage_check(p['reserved_storage_bytes'])
    out.mkdir(parents=True)
    snapshot(out, p)
    seed()
    runtime = Runtime(out / 'runtime', 'future')
    initial = fingerprint(runtime.model)
    assert initial == p['common_initial_trainables_sha256']
    initial_parameters = {n: v.detach().cpu().clone() for n, v in runtime.model.named_parameters() if v.requires_grad}
    assert len(initial_parameters) == 336
    initial_metadata = copy.deepcopy(runtime.initialization)
    anchor = tensor_digest(runtime.model.anchor_readout)
    train, validation = Windows('train'), Windows('validation')
    train_ids = {e['episode_index'] for e in train.episodes}
    validation_ids = {e['episode_index'] for e in validation.episodes}
    assert len(train_ids) == 308 and len(validation_ids) == 71 and not (train_ids & validation_ids)
    samples = {str(i): train.get(i)['key'] for i in p['train_indices']}
    assert samples == p['train_samples']
    parity = native_parity(runtime, train.get(p['train_indices'][0]))
    start = time.monotonic()
    common_fit = fit_validation(runtime, train, p)
    fit_seconds = time.monotonic() - start
    start = time.monotonic()
    common_validation = heldout_validation(runtime, validation, p['validation_indices'])
    validation_seconds = time.monotonic() - start
    write(out / 'common_initial_fit.json', common_fit)
    write(out / 'common_initial_validation.json', common_validation)

    def reset(condition):
        with torch.no_grad():
            for name, parameter in runtime.model.named_parameters():
                if parameter.requires_grad:
                    parameter.copy_(initial_parameters[name])
                    parameter.grad = None
        runtime.initialization = dict(initial_metadata, fit_probe_plan_sha256=p['identity_sha256'],
                                      fit_probe_condition=condition)
        train.coverage.clear()
        train.episodes_used.clear()
        seed()
        assert fingerprint(runtime.model) == initial
        assert tensor_digest(runtime.model.anchor_readout) == anchor

    def save_and_check(condition, retained, opt):
        path = BASE / 'checkpoints' / condition / 'final.pt'
        path.parent.mkdir(parents=True, exist_ok=True)
        safe_storage.storage_check(300_000_000)
        save(path, runtime, opt, retained, train.coverage_report())
        item = train.get(p['train_indices'][retained % len(p['train_indices'])])
        test = restore_test(runtime, train, item, retained, opt, p['alignment_weight'], path, update)
        deploy = deployed_parity(runtime, validation.get(0)['current'])
        assert tensor_digest(runtime.model.anchor_readout) == anchor
        return dict(checkpoint=str(path.resolve()), checkpoint_sha256=sha(path),
                    restoration=test, deployment=deploy, retained_optimizer_updates=retained,
                    lookahead_updates_executed=2, initial_trainables_sha256=initial,
                    coverage=train.coverage_report(), frozen_readout_unchanged=True)

    # Full backward/optimizer and exact restore on new hardware before any fit extension.
    reset('smoke16')
    opt, groups = optimizer(runtime, 1e-5)
    smoke = []
    for i in range(p['smoke_updates']):
        row = update(runtime, train, train.get(p['train_indices'][i % 4]), i, opt,
                     p['alignment_weight'], diagnostic=i == 0)
        smoke.append(row)
        write(out / 'status.json', dict(status='running_smoke', updates=i+1, GPU_job=resources['job']))
    proof = save_and_check('smoke16', p['smoke_updates'], opt)
    smoke_seconds = statistics.median(r['seconds'] for r in smoke[4:])
    remaining = float(os.environ['SLURM_JOB_END_TIME']) - time.time()
    # Lock budget decision before inspecting fit outcomes. Both arms or neither.
    projected = (2 * (p['fit_updates'] + 2) * smoke_seconds * 1.5
                 + 6 * fit_seconds * 1.5 + 2 * validation_seconds * 1.5 + 600)
    timing = dict(median_warm_smoke_update_seconds=smoke_seconds,
        measured_initial_fit_seconds=fit_seconds, measured_initial_validation_seconds=validation_seconds,
        estimated_both_fit_conditions_seconds=projected, available_seconds=remaining,
        gate_passed=projected < remaining, selection_uses_losses=False)
    write(out / 'smoke_completed.json', dict(status='completed', proof=proof, updates=smoke,
        timing=timing, parameter_groups=groups))
    del opt
    gc.collect()
    torch.cuda.empty_cache()
    if not timing['gate_passed']:
        write(BASE / 'fit_not_run.json', dict(status='not_run_resource_projection', timing=timing,
                                            reason='Both fit arms deferred before viewing fit results.'))
        write(BASE / 'status.json', dict(status='completed_smoke_fit_not_run', GPU_job=resources['job']))
        return

    results = {}
    for condition in p['condition_order']:
        reset(condition)
        directory = out / condition
        directory.mkdir()
        opt, parameter_groups = optimizer(runtime, p['bridge_learning_rates'][condition])
        write(directory / 'initialization.json', dict(common_trainables_sha256=initial,
            metadata=runtime.initialization, parameter_groups=parameter_groups,
            optimizer_groups=[{k: v for k, v in g.items() if k != 'params'} for g in opt.param_groups],
            initial_fit_reused_from=str(out / 'common_initial_fit.json'),
            initial_validation_reused_from=str(out / 'common_initial_validation.json')))
        curves = [dict(step=0, **{k:v for k,v in common_fit.items() if k!='samples'})]
        for i in range(p['fit_updates']):
            item = train.get(p['train_indices'][i % 4])
            row = update(runtime, train, item, i, opt, p['alignment_weight'], diagnostic=i == 0)
            with (directory / 'updates.jsonl').open('a') as stream:
                stream.write(json.dumps(row) + '\n')
            if (i + 1) % 16 == 0:
                status = dict(status='running', condition=condition, updates=i+1, GPU_job=resources['job'])
                write(BASE / 'status.json', status)
                print(condition, i + 1, row['action_loss'], row['representation_loss'], flush=True)
            if i + 1 in p['fit_checkpoints']:
                observed = fit_validation(runtime, train, p)
                write(directory / f'fit_{i+1:05d}.json', observed)
                curves.append(dict(step=i+1, **{k:v for k,v in observed.items() if k!='samples'}))
        write(directory / 'fit_curve.json', curves)
        heldout = heldout_validation(runtime, validation, p['validation_indices'])
        write(directory / 'heldout_00512.json', heldout)
        proof = save_and_check(condition, p['fit_updates'], opt)
        result = dict(status='completed', condition=condition, bridge_lr=p['bridge_learning_rates'][condition],
            fit_curve=curves, heldout_initial=common_validation['mean_representation_loss'],
            heldout_final=heldout['mean_representation_loss'],
            heldout_action_initial=common_validation['mean_action_loss'],
            heldout_action_final=heldout['mean_action_loss'],
            **proof)
        write(directory / 'GPU_completed.json', result)
        results[condition] = result
        del opt
        gc.collect()
        torch.cuda.empty_cache()
    result = dict(status='completed', utc=now(), resources=resources,
        plan_sha256=p['identity_sha256'], native_C0_parity=parity, smoke=str(out/'smoke_completed.json'),
        initial_trainables_sha256=initial, training_windows=samples, timing=timing,
        conditions=results, new_scored_rollouts=0, teacher_readout_not_policy_input=True,
        precision_and_gain_unchanged=True, no_main_runs_modified=True,
        optimizer_updates_executed=p['smoke_updates']+2+2*(p['fit_updates']+2),
        inference_note='Policy parity checked after teacher and loss-only readout removal; no simulator evaluation.')
    write(out / 'GPU_completed.json', result)
    write(BASE / 'GPU_completed.json', dict(status='completed', result=str(out/'GPU_completed.json'),
                                          sha256=sha(out/'GPU_completed.json')))
    write(BASE / 'status.json', dict(status='completed_GPU', GPU_job=resources['job'], CPU_verification='pending'))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        write(BASE / 'failed.json', dict(status='failed', utc=now(), GPU_job=os.environ.get('SLURM_JOB_ID'),
                                        traceback=traceback.format_exc()))
        raise
