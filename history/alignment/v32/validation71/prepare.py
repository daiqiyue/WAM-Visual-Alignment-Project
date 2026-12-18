"""Lock the sampled-action5000 endpoint and common142 metrics before its outcomes."""
import ast
from datetime import datetime, timezone
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from .common import HERE, ROOT, PREVIOUS, SETTINGS, endpoint_module, read, sha, digest, checked, legacy_protocol


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    assert 'torch' not in sys.modules
    assert not (HERE/'evidence/offline_plan.json').exists()
    parent = checked(ROOT/'alignment/v21/validation71/offline_plan.json')
    sources = dict(parent['sources'])
    endpoints = {}
    for setting in SETTINGS:
        module = endpoint_module(setting)
        training, _, evaluation = module.source_gate()
        for name, expected in evaluation['sources'].items():
            assert name not in sources or sources[name] == expected, name
            sources[name] = expected
        # Exact original training endpoint path, not best-checkpoint selection.
        label = training['labels']['full']
        endpoints[setting] = dict(step=5000,
            training_plan_sha256=training['identity_sha256'],
            evaluation_source_sha256=evaluation['identity_sha256'],
            checkpoint=str(module.BASE/'outputs'/label/module.MODE/'seed0/step_05000_locked.pt'),
            sha256=None, requires='Actual full5000 CPU admission; all336 policy tensors restored exactly, no auxiliary head')
    controls = []
    paths = list(HERE.glob('*.py')) + list(HERE.glob('*.sbatch'))
    paths += [ROOT/'alignment/v21/validation71/offline_plan.json',
              ROOT/'alignment/v21/validation71/offline_eval.py']
    for key, label in [('new_aug', 'background_aug'), ('new_memory', 'uniform_memory')]:
        directory = ROOT/'alignment/v21/validation71'
        proof_path = directory/f'{key}_admission.json'
        proof = read(proof_path)
        assert proof['passed'] and proof['original20_all_existing_scalars_exact']
        result_path = directory/f'outputs/{key}/attempt0/GPU_result.json'
        result = read(result_path)
        assert sha(result['metrics_path']) == result['metrics_sha256']
        controls.append(dict(setting=label, admission=str(proof_path), metrics=result['metrics_path'],
                             checkpoint_sha256=result['checkpoint_sha256']))
        paths += [proof_path, result_path, Path(result['metrics_path'])]
    for path in paths:
        if path.suffix == '.py':
            ast.parse(path.read_text(), filename=str(path))
        if path.suffix == '.sbatch':
            subprocess.run(['bash', '-n', str(path)], check=True)
        sources[str(path.relative_to(ROOT))] = sha(path)
    from .offline_eval import adapt, UNMEASURED, DOMAINS
    from v20.retry1.diagnostics.validation71 import offline_eval as native
    adapted = adapt(inspect.getsource(native.main))
    ast.parse(adapted)
    from .offline_eval import common_scalar_parity
    import copy
    fixture = read(controls[0]['metrics'])
    original20_path = ROOT/'alignment/v21/outputs/optical_background5000_attempt0/native_official_aug/seed0/validation_05000.json'
    reference = read(original20_path)
    reference.update({key: -123.0 for key in UNMEASURED})
    for row in reference['samples']:
        for domain in DOMAINS:
            row[domain+'_sampled_action_loss']=-123.0
            row[domain+'_sampled_command_deltas']={'unmeasured_fixture':-123.0}
    match = common_scalar_parity(fixture, reference)
    assert match['passed'] and match['scalar_checks'] > 300
    altered = copy.deepcopy(fixture)
    key = reference['samples'][0]['sample']
    row = next(r for r in altered['samples'] if r['sample'] == key)
    row['action_loss'] += 1.0
    assert not common_scalar_parity(altered, reference)['passed']
    protocol = legacy_protocol()
    plan = dict(state='locked_before_sampled-action5000_142_result', created_UTC=datetime.now(timezone.utc).isoformat(),
        endpoints=endpoints, original_validation_protocol_sha256=protocol['identity_sha256'],
        read_only_controls=controls, reported_metrics=parent['reported_metrics'],
        aggregation=parent['aggregation'], original20_admission=parent['original20_admission'],
        windows=142, episodes=71, new_training_updates=0, new_policy_rollouts=0,
        sampling='Same cached142 windows/71 validation episodes; no new render, trajectory or sample selection',
        original20_vs142=parent['original20_vs142'],
        fixed_C0_scope='Common frozen-C0 diagnostic only; expert endpoint training has no pointwise Memory loss.',
        metric_interpretation='Memory MSE is descriptive. Twenty sampled-action aggregates including four expert endpoint MSEs are only measured in original20 logs; '
                              'no sampled-action aggregate parity or full142 sampled-action measurements are claimed.',
        restored_comparison='Original loader and unchanged validator prove all336 deployed parameters exact; checkpoint never modified',
        explicitly_unmeasured_sampled_action_aggregates=sorted(UNMEASURED),
        new_GPU_jobs=1, formal_or_reserved=False, goal_achieved=False,
        adapted_native_main_sha256=__import__('hashlib').sha256(adapted.encode()).hexdigest(), sources=sources)
    plan['identity_sha256'] = digest(plan)
    with (HERE/'evidence/offline_plan.json').open('x') as f:
        json.dump(plan, f, indent=2)
    from .common import plan_gate
    assert plan_gate() == plan and 'torch' not in sys.modules
    proof = dict(passed=True, CPU_job=os.environ['SLURM_JOB_ID'], plan_sha256=plan['identity_sha256'],
        unchanged_cached_data_and_native_metrics=True, reused_control_endpoints=2,
        comparison_view_fixture_passed=True, real_common_scalar_mismatch_detected=True,
        fixture_compared_common_scalars=match['scalar_checks'],
        explicitly_unmeasured_sampled_action_aggregates=sorted(UNMEASURED),
        endpoints_locked_together=SETTINGS, Torch_imported=False, new_GPU_jobs=0,
        new_training_updates=0, new_policy_rollouts=0)
    with (HERE/'evidence/CPU_preflight.json').open('x') as f:
        json.dump(proof, f, indent=2)
    print(json.dumps(proof, indent=2))


if __name__ == '__main__':
    main()
