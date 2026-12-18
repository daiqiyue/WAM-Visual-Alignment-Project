"""Gated paired continuation; never rewrites the completed 2000-step cohort."""
import argparse
import copy
import hashlib
import json
import os
import shutil
import socket
import subprocess
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
PLAN = BASE / 'evidence/continuation4000_plan.json'
MODES = ['augmentation_only', 'memory_consistency']


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def wall_seconds(value):
    days = 0
    if '-' in value:
        prefix, value = value.split('-', 1)
        days = int(prefix)
    hours, minutes, seconds = map(int, value.split(':'))
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def check_allocation(plan, phase):
    job = os.environ.get('SLURM_JOB_ID', '')
    assert job.isdigit(), 'GPU work requires an allocated Slurm job'
    reply = subprocess.run(['scontrol', 'show', 'job', '-o', job], check=True,
                           capture_output=True, text=True, timeout=15)
    fields = dict(part.split('=', 1) for part in reply.stdout.split() if '=' in part)
    assert fields['NodeList'] == socket.gethostname().split('.')[0], 'Run only on the allocated single compute node'
    assert fields['UserId'].endswith(f'({os.getuid()})'), 'Allocation must belong to the current user'
    cap = plan['GPU_caps_seconds']['smoke' if phase == 'smoke' else 'training']
    assert wall_seconds(fields['TimeLimit']) <= cap, 'Requested allocation exceeds the selected stage cap'
    resources = dict(part.split('=', 1) for part in fields['AllocTRES'].split(',') if '=' in part)
    assert resources.get('gres/gpu') == '1', 'Budget assumes exactly one allocated GPU'


def gate(phase):
    # This precedes all torch/runtime imports and any GPU initialization.
    assert PLAN.exists(), 'No selected continuation plan; no GPU work is admitted'
    plan = read(PLAN)
    assert phase == 'full', 'This budget revision admits no additional GPU smoke'
    proof_path = BASE / 'evidence/continuation_smoke_CPU_verification.json'
    assert sha(proof_path) == plan['smoke_CPU_verification_sha256']
    proof = read(proof_path)
    assert proof['status'] == 'passed_CPU_artifact_verification'
    assert proof['component_updates_complete'] == 32 and proof['paired_sample_order_exact']
    assert proof['plan_sha256'] == plan['smoke_parent_plan_sha256']
    assert proof['enclosing_Slurm_state'] == 'TIMEOUT'
    assert digest({k: v for k, v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    assert plan['decision'] == 'selected_matched_training_adequacy'
    assert plan['modes'] == MODES and plan['initial_step'] == 2000 and plan['total_updates'] == 4000
    assert plan['new_visual_teacher'] is None and plan['training_recipe_changed'] is False
    assert sum(plan['GPU_caps_seconds'].values()) <= 18000
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    completed = read(BASE / 'evidence/closedloop_summary.json')
    assert completed['status'] == 'completed' and completed['valid'] == 80
    assert completed['initial_pairing_verified'] == 40
    assert sha(BASE / 'evidence/continuation_budget_decision.json') == plan['decision_sha256']
    for model in plan['resume_models']:
        assert model['step'] == 2000 and sha(model['checkpoint']) == model['sha256']
    if phase == 'full':
        for mode in MODES:
            state = read(BASE / 'outputs' / plan['smoke_label'] / mode / 'seed0/status.json')
            assert state['status'] == 'completed' and state['updates_completed'] == 2016
            assert state['resume_test']['passed'] and state['inference_test']['exact_repeat']
            probe = read(BASE / 'outputs' / plan['smoke_label'] / mode / 'seed0/validation_instrumentation_test.json')
            assert probe['passed'] and probe['RNG_restored'] and probe['module_modes_restored']
    return plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['full'], required=True)
    args = parser.parse_args()
    plan = gate(args.phase)
    check_allocation(plan, args.phase)
    from . import train as native
    import numpy as np
    import torch
    from v6.checkpoint import rng, restore_rng
    from v6.data import Windows
    from v6.storage import link_checkpoint

    core = native.core
    original_run, original_write, original_save = core.run, core.write, core.save
    label = plan['smoke_label'] if args.phase == 'smoke' else plan['label']
    updates = 2016 if args.phase == 'smoke' else 4000
    resume = {m['mode']: m for m in plan['resume_models']}
    validation = None

    def provenance_write(path, value):
        if path.name == 'protocol.json':
            mode = path.parent.parent.name
            value.update(continuation_plan_sha256=plan['identity_sha256'],
                         initial_step=2000, new_updates=updates - 2000,
                         resume_checkpoint_sha256=resume[mode]['sha256'],
                         effective_alignment_weight=0.0 if mode == 'augmentation_only' else .1,
                         checkpoint_selection='fixed total step; no rollout-driven selection')
        original_write(path, value)

    def retained_save(path, runtime, optimizer, step, coverage):
        nonlocal validation
        size = original_save(path, runtime, optimizer, step, coverage)
        retain = [2016] if args.phase == 'smoke' else plan['retained_checkpoint_steps']
        if step in retain:
            alias = Path(path).with_name(f'step_{step:05d}_locked.pt')
            target = Path(path).resolve().with_name(alias.name)
            if target.exists():
                assert sha(target) == sha(Path(path).resolve())
            else:
                os.link(Path(path).resolve(), target)
            link_checkpoint(alias, target)
        # Extra measurements preserve all global RNGs and module mode flags.
        # The completed 2000-step training core and update arithmetic stay intact.
        smoke_probe = args.phase == 'smoke' and step == 2016
        if smoke_probe or (args.phase == 'full' and step in plan['additional_validation_steps']):
            name = f'validation_instrumentation_check_{step:05d}.json' if smoke_probe else f'validation_{step:05d}.json'
            destination = Path(path).parent / name
            assert not destination.exists(), 'An actual measurement must not be overwritten'
            if validation is None:
                validation = Windows('validation')
            indices = []
            for task in range(10):
                first = next(i for i, e in enumerate(validation.episodes) if e['task_index'] == task)
                indices.extend([2 * first, 2 * first + 1])
            state = rng()
            flags = [(module, module.training) for module in runtime.model.modules()]
            try:
                metrics = native.validate(runtime, validation, indices)
                original_write(destination, metrics)
                if smoke_probe:
                    assert metrics == read(Path(path).parent / f'validation_{step:05d}.json')
                else:
                    with destination.with_name('validation_curve.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(step=step, **{k: v for k, v in metrics.items() if k != 'samples'})) + '\n')
            finally:
                runtime.reference_cache.clear()
                restore_rng(state)
                for module, flag in flags:
                    module.training = flag
            if smoke_probe:
                restored = rng()
                assert state['python'] == restored['python']
                assert state['numpy'][0] == restored['numpy'][0]
                assert np.array_equal(state['numpy'][1], restored['numpy'][1])
                assert state['numpy'][2:] == restored['numpy'][2:]
                assert torch.equal(state['torch'], restored['torch'])
                assert len(state['cuda']) == len(restored['cuda'])
                assert all(torch.equal(a, b) for a, b in zip(state['cuda'], restored['cuda']))
                assert all(module.training == flag for module, flag in flags)
                original_write(Path(path).parent / 'validation_instrumentation_test.json',
                               dict(passed=True, repeated_fixed_metrics_exact=True,
                                    RNG_restored=True, module_modes_restored=True,
                                    next_update_restore_test='performed by unchanged training core'))
        return size

    def resumed_run(arguments, mode):
        arguments = copy.copy(arguments)
        arguments.label, arguments.updates = label, updates
        arguments.resume = resume[mode]['checkpoint']
        out = BASE / 'outputs' / label / mode / 'seed0'
        assert not out.exists(), 'Choose a distinct attempt; preserve all previous results'
        out.mkdir(parents=True)
        original_write(out / 'continuation_contract.json', dict(plan_sha256=plan['identity_sha256'], phase=args.phase,
                       initial_step=2000, target_step=updates, resume_model=resume[mode]))
        for relative, expected in plan['sources'].items():
            source = ROOT / relative
            assert sha(source) == expected
            destination = out / 'source_snapshot_continuation' / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        history = out / 'inherited_measurements'
        history.mkdir()
        prior = Path(resume[mode]['checkpoint']).parent
        for name in ['validation_00000.json', 'validation_01000.json', 'validation_02000.json',
                     'validation_curve.jsonl', 'protocol.json', 'coverage.json', 'input_contract.json']:
            shutil.copyfile(prior / name, history / name)
        return original_run(arguments, mode)

    core.write, core.save, core.run = provenance_write, retained_save, resumed_run
    native.main()


if __name__ == '__main__':
    main()
