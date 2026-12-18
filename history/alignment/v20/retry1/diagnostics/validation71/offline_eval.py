"""Read-only142-window validation with exact original20 scalar admission."""
import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from .offline_common import SETTINGS, HERE, ROOT, gate, output, read, original


def parity(metrics, reference):
    import numpy as np
    indexed = {r['sample']: r for r in metrics['samples']}
    subset = [indexed[r['sample']] for r in reference['samples']]
    assert len(subset) == reference['windows'] == 20
    checks, mismatches = 0, []
    for expected, actual in zip(reference['samples'], subset):
        for key, value in expected.items():
            checks += 1
            if actual[key] != value:
                mismatches.append(dict(sample=expected['sample'], field=key, expected=value, actual=actual[key]))
    for key, value in reference.items():
        if not key.startswith('mean_'):
            continue
        field = key[5:]
        if field == 'training_target_memory_error':
            field = 'fixed_C0_official_optical_memory_error'
        observed = [r[field] for r in subset if r[field] is not None]
        actual = float(np.mean(observed)) if observed else None
        checks += 1
        if actual != value:
            mismatches.append(dict(field=key, expected=value, actual=actual))
    assert sum(r['video_loss'] is not None for r in subset) == reference['video_loss_windows']
    return dict(passed=not mismatches, original_windows=20, original_episodes=10,
                scalar_checks=checks, mismatches=mismatches, original_samples=[r['sample'] for r in subset])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--setting', choices=SETTINGS, required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    from v18.teacher_contract import allocation
    allocation()
    plan, model, old_metrics_path = gate(args.setting)
    assert 'torch' not in sys.modules
    if args.check_only:
        print('Actual fixed5000/source/data/one-H100 gates passed before Torch', flush=True)
        return
    import torch
    import numpy as np
    from v6.checkpoint import rng
    from v20.retry1.state_audit import exact
    from v16 import objective as moving
    from v20.retry1 import objective as fixed
    from .data import Windows, augmented_cache
    assert torch.cuda.device_count() == 1 and 'H100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    destination = output(args.setting)
    destination.mkdir(parents=True, exist_ok=False)
    statuspath = destination / 'status.json'
    status = dict(state='running', GPU_job=os.environ['SLURM_JOB_ID'], setting=args.setting,
                  plan_sha256=plan['identity_sha256'], checkpoint_sha256=model['sha256'],
                  windows_planned=142, episodes_planned=71, new_policy_rollouts=0, new_training_updates=0)
    statuspath.write_text(json.dumps(status, indent=2) + '\n')
    try:
        staged = Path(os.environ['DIT4DIT_ROBOT_DIR']) / 'verified_C0.json'
        assert read(staged)['job_id'] == os.environ['SLURM_JOB_ID']
        shutil.copyfile(staged, destination / 'verified_C0_staging.json')
        if args.setting == SETTINGS[0]:
            from v16.evaluation.evaluator import runtime as factory, checked_load
        else:
            from v20.retry1.evaluation.evaluator import runtime as factory, checked_load
        runtime = factory(destination, 'native_official_memory', 0, inference=False)
        payload = checked_load(model['checkpoint'], runtime)
        assert payload['step'] == 5000
        runtime.reference_cache.clear()
        runtime.model.eval()
        before = rng()
        modes = [(module, module.training) for module in runtime.model.modules()]
        versions = {n: (id(p), p._version) for n, p in runtime.model.named_parameters() if p.requires_grad}
        hooks = [(m, len(m._forward_hooks), len(m._forward_pre_hooks)) for m in runtime.model.modules()]
        source_getters = (moving.augmented_cache, fixed.augmented_cache)
        prior_flag = getattr(runtime, 'fixed_C0_reference', False)
        runtime.fixed_C0_reference = True  # Diagnostic only, after strict checkpoint loading.
        moving.augmented_cache = fixed.augmented_cache = augmented_cache
        data = Windows()
        try:
            torch.cuda.synchronize()
            started = time.monotonic()
            metrics = fixed.validate(runtime, data, list(range(142)))
            torch.cuda.synchronize()
            seconds = time.monotonic() - started
        finally:
            moving.augmented_cache, fixed.augmented_cache = source_getters
            runtime.fixed_C0_reference = prior_flag
        assert exact(before, rng())
        assert all(module.training == mode for module, mode in modes)
        assert versions == {n: (id(p), p._version) for n, p in runtime.model.named_parameters() if p.requires_grad}
        assert all(len(m._forward_hooks) == a and len(m._forward_pre_hooks) == b for m, a, b in hooks)
        reference = read(old_metrics_path)
        if args.setting == SETTINGS[0]:
            metrics['teacher_target_scope'] = reference['teacher_target_scope']
            metrics['additional_fixed_C0_scope'] = 'Independent frozen-C0 diagnostics; actual baseline training used moving clean targets'
            metrics.pop('mean_training_target_memory_error', None)
        with (destination / 'metrics_unadmitted.json').open('x') as stream:
            stream.write(json.dumps(metrics, indent=2) + '\n')
        match = parity(metrics, reference)
        with (destination / 'original20_scalar_parity.json').open('x') as stream:
            stream.write(json.dumps(match, indent=2) + '\n')
        assert match['passed'], match['mismatches'][:6]
        own = {n: p for n, p in runtime.model.named_parameters() if p.requires_grad}
        assert len(own) == 336 and set(own) == set(payload['parameters'])
        assert all(torch.equal(p.detach().cpu(), payload['parameters'][n]) for n, p in own.items())
        assert metrics['windows'] == 142 and metrics['episodes'] == 71
        aggregates = []
        for key in plan['reported_metrics']:
            field = key[5:]
            task_means = []
            for task in range(10):
                values = [r[field] for r in metrics['samples'] if r['task_index'] == task and r[field] is not None]
                assert values
                task_means.append(float(np.mean(values)))
            aggregates.append(dict(metric=key, window_micro_mean=metrics[key],
                                   equal10_dataset_task_macro_mean=float(np.mean(task_means))))
        result = dict(passed=True, state='GPU142_validation_and_original20_exact_pending_CPU_terminal_admission',
            GPU_job=os.environ['SLURM_JOB_ID'], setting=args.setting, plan_sha256=plan['identity_sha256'],
            checkpoint=str(model['checkpoint']), checkpoint_sha256=model['sha256'], checkpoint_step=5000,
            trainable_tensors=336, restored_parameters_exact_and_unchanged_after_validation=True,
            original20_scalar_parity=match, original20_validation_sha256=original.sha(old_metrics_path),
            RNG_modes_hooks_and_parameter_identity_version_unchanged=True,
            windows=142, episodes=71, aggregates=aggregates, metrics_path=str(destination/'metrics_unadmitted.json'),
            metrics_sha256=original.sha(destination/'metrics_unadmitted.json'), validation_elapsed_seconds=seconds,
            validation_timing_scope='Whole four-condition action FM + video FM + frozenC0 diagnostics; not control latency',
            parent_peak_Torch_allocated_bytes=torch.cuda.max_memory_allocated(),
            new_training_updates=0, new_policy_rollouts=0, success_rate=None, human_reviews=0,
            goal_achieved=False, limitations='Same predeclared142 windows/71 original post-training held-out episodes; '
                'C0 pretraining saw libero_all. Offline losses do not establish OOD control improvement. '
                'Dataset task IDs here differ from benchmark policy IDs.')
        with (destination / 'GPU_result.json').open('x') as stream:
            stream.write(json.dumps(result, indent=2) + '\n')
        status.update(state='completed_GPU_computation_CPU_admission_pending', windows_completed=142, episodes_completed=71)
        print(json.dumps({k: v for k, v in result.items() if k != 'original20_scalar_parity'}, indent=2), flush=True)
    except Exception:
        status.update(state='failed_offline_diagnostic_not_policy_failure', error=traceback.format_exc())
        raise
    finally:
        status['finished_UTC'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        statuspath.write_text(json.dumps(status, indent=2) + '\n')


if __name__ == '__main__':
    main()
