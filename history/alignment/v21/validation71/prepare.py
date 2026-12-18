"""Fix three missing endpoints and all ten original142 metrics; no new data/render."""
import ast
import datetime
import json
import os
import subprocess
import sys
from .common import HERE, ROOT, BASE, PREVIOUS, read, sha, digest, checked
from v21.evaluation.common import source_gate


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    assert 'torch' not in sys.modules
    target = HERE / 'offline_plan.json'
    assert not target.exists()
    training, evaluation = source_gate()
    parent = checked(PREVIOUS / 'offline_plan.json')
    sources = dict(evaluation['sources'])
    for name, value in parent['sources'].items():
        if name in sources:
            assert sources[name] == value, name
        sources[name] = value
    from v16.evaluation.common import admitted_models
    old_aug = next(m for m in admitted_models() if m['mode'] == 'native_official_aug')
    old_memory = read(PREVIOUS / 'offline_moving_Memory_admission.json')
    assert old_memory['passed'] and old_memory['original20_all_existing_scalars_exact']
    files = list(HERE.glob('*.py')) + list(HERE.glob('*.sbatch'))
    files += [BASE / 'evaluation/source_plan.json', PREVIOUS / 'offline_plan.json',
              PREVIOUS / 'offline_eval.py', PREVIOUS / 'offline_common.py',
              PREVIOUS / 'offline_moving_Memory_admission.json',
              PREVIOUS / 'offline_outputs/moving_Memory/attempt0/GPU_result.json',
              PREVIOUS / 'offline_outputs/moving_Memory/attempt0/metrics_unadmitted.json',
              PathForMetrics(old_aug)]
    for path in files:
        if path.suffix == '.py':
            ast.parse(path.read_text(), filename=str(path))
        if path.suffix == '.sbatch':
            subprocess.run(['bash', '-n', str(path)], check=True)
        sources[str(path.relative_to(ROOT))] = sha(path)
    checkpoints = [dict(setting='old_aug', step=5000, checkpoint=old_aug['checkpoint'], sha256=old_aug['sha256'])]
    for setting, mode in [('new_aug', 'native_official_aug'), ('new_memory', 'native_official_memory')]:
        checkpoints.append(dict(setting=setting, step=5000,
            checkpoint=str(BASE / 'outputs' / training['labels']['full'] / mode / 'seed0/step_05000_locked.pt'),
            sha256=None, requires='Actual full5000 CPU admission for BOTH new arms, exact trainable/source restore'))
    protocol = read(PREVIOUS / 'validation_protocol.json')
    plan = dict(state='frozen_before_any_new_v21_142_endpoint_scores',
        created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        training_plan_sha256=training['identity_sha256'], evaluation_source_sha256=evaluation['identity_sha256'],
        original_validation_protocol_sha256=protocol['identity_sha256'],
        window_plan_sha256=protocol['window_plan_sha256'], labels_sha256=protocol['labels_sha256'],
        new_endpoints=checkpoints, reused_old_Memory_checkpoint_sha256=old_memory['checkpoint_sha256'],
        reused_old_Memory_CPU=old_memory['CPU_job'], reused_old_Memory_GPU=old_memory['GPU_job'],
        reported_metrics=parent['reported_metrics'], aggregation=parent['aggregation'],
        original20_admission=parent['original20_admission'],
        fixed_C0_scope='Read-only common representation diagnostic for every endpoint; actual training target is moving clean memory or weight0.',
        windows=142, episodes=71, sampling='Exact original sparse indices0..141 and original noise seeds',
        original20_vs142='Keep original20 training curves separate; do not splice142 means into them',
        new_GPU_jobs=3, reused_GPU_endpoints=1, new_render_jobs=0, new_training_updates=0, new_policy_rollouts=0,
        control_benefit='Offline losses never count as control successes or checkpoint selection',
        resource_policy='One allocatedH100 per endpoint; actual QOS; no user GPU-hour soft cap',
        formal_or_reserved=False, goal_achieved=False, sources=sources)
    plan['identity_sha256'] = digest(plan)
    with target.open('x') as stream:
        stream.write(json.dumps(plan, indent=2) + '\n')
    from .offline_eval import adapt
    from v20.retry1.diagnostics.validation71 import offline_eval as native
    import inspect
    ast.parse(adapt(inspect.getsource(native.main)))
    from .common import plan_gate, gate, reused_memory
    assert plan_gate() == plan
    assert gate('old_aug')[1]['sha256'] == old_aug['sha256']
    _, result, metrics = reused_memory()
    assert metrics['windows'] == 142 and len(metrics['samples']) == 142
    assert 'torch' not in sys.modules
    proof = dict(passed=True, CPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'], checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        pinned_sources=len(sources), old_aug_checkpoint_sha256=old_aug['sha256'],
        reused_old_Memory_metrics_sha256=result['metrics_sha256'], original142_data_and_indices_reused=True,
        native_validator_only_endpoint_factory_and_target_scope_adapted=True,
        Torch_imported=False, new_GPU_jobs=0, new_policy_rollouts=0)
    with (HERE / 'CPU_preflight.json').open('x') as stream:
        stream.write(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(proof, indent=2))


def PathForMetrics(model):
    from pathlib import Path
    return Path(model['checkpoint']).parent / 'validation_05000.json'


if __name__ == '__main__':
    main()
