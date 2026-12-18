"""Freeze two predeclared endpoints and offline metrics before any expanded score."""
import ast
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from .offline_common import HERE, ROOT, original, read, gate


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert 'torch' not in sys.modules
    protocol = read(HERE / 'validation_protocol.json')
    paths = [HERE / n for n in [
        'offline_common.py', 'offline_eval.py', 'offline_audit.py', 'offline.sbatch',
        'offline_audit.sbatch', 'prepare_offline.py', 'submit_offline.py',
        'data.py', 'cache.py', 'validation_protocol.json', 'windows.json', 'qualification.json',
        'full_render_admission.json', 'optical_plan.json', 'optical_cache_admission.json',
        'optical_lookup_future_independence.json']]
    paths += [HERE.parents[1] / n for n in ['training_plan.json', 'evaluation/source_plan.json',
        'evaluation/common.py', 'evaluation/evaluator.py', 'student.py', 'driver.py', 'objective.py', 'state_audit.py']]
    paths += [ROOT / 'alignment' / n for n in [
        'v16/evaluation/common.py', 'v16/evaluation/evaluator.py', 'v16/objective.py', 'v16/data.py',
        'v16/driver.py', 'v14/data.py', 'v14/render_cache.py', 'v6/checkpoint.py',
        'v19/diagnostics/fixed_C0_target_probe/reference.py', 'v18/teacher_contract.py', 'v6/stage.py']]
    for name in ['runtime.py', 'readout.py', 'teachers.py', 'data.py', 'storage.py', 'train.py']:
        paths.append(ROOT / 'alignment/v6' / name)
    baseline = Path(protocol['endpoints'][0]['checkpoint'])
    paths.append(baseline.parent / 'validation_05000.json')
    optical = read(HERE / 'optical_cache_admission.json')
    paths.append(Path(optical['RGB_path']))
    paths.append(Path(read(HERE / 'qualification.json')['arrays_path']))
    for row in read(HERE / 'full_render_admission.json')['rows']:
        paths += [Path(row['RGB_path']), Path(row['metadata_path'])]
    sources = {}
    for path in sorted(set(paths)):
        key = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        sources[key] = original.sha(path)
        if path.suffix == '.py':
            ast.parse(path.read_text(), filename=str(path))
        if path.suffix == '.sbatch':
            subprocess.run(['bash', '-n', str(path)], check=True)
    training = read(HERE.parents[1] / 'training_plan.json')
    evaluation = read(HERE.parents[1] / 'evaluation/source_plan.json')
    plan = dict(status='frozen_before_any142_model_scores',
        created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        protocol_sha256=protocol['identity_sha256'], training_plan_sha256=training['identity_sha256'],
        evaluation_source_sha256=evaluation['identity_sha256'], sources=sources,
        endpoints=protocol['endpoints'], reported_metrics=protocol['common_metrics'] + protocol['fixed_C0_metrics'],
        aggregation=['all142_window_micro_mean', 'equal10_dataset_task_macro_mean'],
        aggregation_limits='Two windows per episode; dataset task IDs differ from policy IDs. No extra independent demonstrations, bootstrap, or control claim.',
        original20_admission='All originally stored per-window scalar fields and recomputed means must match exactly; original seeds and sparse indices preserved.',
        fixed_C0_baseline_scope='Additional frozen-C0 diagnostic only; original baseline actually trained against moving clean targets.',
        maximum_new_GPU_jobs=2, maximum_new_policy_rollouts=0, new_training_updates=0,
        GPU_resource=dict(account='ece', qos='coe-ice', partition='coe-gpu', H100=1, minutes_per_endpoint=45),
        endpoints_order='Old admitted5000 can run first; candidate only after actual CPU6911230 completion. No intermediate checkpoint substitutions.',
        goal_achieved=False)
    plan['identity_sha256'] = original.digest(plan)
    with (HERE / 'offline_plan.json').open('x') as stream:
        stream.write(json.dumps(plan, indent=2) + '\n')
    checked, model, old_metrics = gate('moving_Memory')
    assert checked['identity_sha256'] == plan['identity_sha256']
    assert 'torch' not in sys.modules
    proof = dict(passed=True, checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        plan_sha256=plan['identity_sha256'], pinned_sources=len(sources),
        original_available_checkpoint_sha256=model['sha256'], original20_metrics_sha256=original.sha(old_metrics),
        parsed_python_and_shell_sources=True, Torch_imported=False, CUDA_initialized=False,
        original20_model_scalar_parity='not_run', expanded_model_scores='not_run',
        new_training_updates=0, new_policy_rollouts=0)
    with (HERE / 'offline_CPU_preflight.json').open('x') as stream:
        stream.write(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(proof, indent=2))


if __name__ == '__main__':
    main()
