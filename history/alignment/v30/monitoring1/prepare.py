"""CPU fixtures using existing measured16 data; no model or optimizer execution."""
import ast
import copy
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from .common import HERE, EV, BASE, ROOT, training_gate, read, sha, digest
from .records import point, validated_point, prefix, audit_inputs


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['SLURM_JOB_ID']
    assert 'torch' not in sys.modules
    training, old = training_gate()
    first = ROOT / 'alignment/v21/outputs/optical_background_smoke16_attempt0/native_official_aug/seed0'
    second = BASE / 'outputs' / training['labels']['zero'] / 'sampled_visual_gradient_route/seed0'
    a, b = point(first, 16), point(second, 16)
    assert [(r['sample'],r['task_index']) for r in a['samples']] == [(r['sample'],r['task_index']) for r in b['samples']]
    audit_inputs({'old_zero16':prefix(first,16), 'new_zero16':prefix(second,16)},
                 {'old_zero16':[a], 'new_zero16':[b]})
    aggregates = [json.loads(line) for line in (second/'validation_curve.jsonl').read_text().splitlines()]
    aggregate = next(r for r in aggregates if r['step'] == 16)
    document = read(second/'validation_00016.json')
    assert 'samples' not in aggregate
    validated_point(document, aggregate, 16)
    def rejects(document, aggregate, step):
        try:
            validated_point(document, aggregate, step)
        except AssertionError:
            return True
        return False
    damaged = copy.deepcopy(document); damaged['mean_action_loss'] += 1
    assert rejects(damaged, aggregate, 16)
    assert rejects(document, aggregate, 500)
    damaged = copy.deepcopy(b); damaged['samples'][0]['sample'] += ':invalid'
    try:
        audit_inputs({'a':prefix(first,16),'b':prefix(second,16)}, {'a':[a],'b':[damaged]})
    except AssertionError:
        sample_mismatch_caught = True
    else:
        sample_mismatch_caught = False
    assert sample_mismatch_caught
    previous = read(ROOT/'alignment/v29/evidence/full_admission.json')
    reference = ROOT/'alignment/v21/outputs'/old['labels']['full']
    paths = dict(aug=str(reference/'native_official_aug/seed0'),
                 memory=str(reference/'native_official_memory/seed0'),
                 v29=str(Path(previous['runs'][0]['checkpoint']).parent),
                 v30=str(BASE/'outputs'/training['labels']['full']/'sampled_visual_gradient_route/seed0'))
    sources = dict(training['sources'])
    files = list(HERE.glob('*.py')) + list(HERE.glob('*.sbatch'))
    files += [ROOT/'alignment/v26/analysis/curves.py',ROOT/'alignment/v29/evidence/full_admission.json']
    for directory in list(paths.values())[:3]:
        files += [Path(directory)/'updates.jsonl',Path(directory)/'validation_curve.jsonl']
        files += [Path(directory)/f'validation_{step:05d}.json' for step in [0,500,1000,2000,2500,3500,5000]]
    for path in files:
        if path.suffix == '.py': ast.parse(path.read_text())
        if path.suffix == '.sbatch': subprocess.run(['bash','-n',str(path)],check=True)
        sources[str(path.relative_to(ROOT))] = sha(path)
    plan = dict(state='locked_descriptive_CPU_monitoring_before500_observed',
        created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),CPU_preflight_job=os.environ['SLURM_JOB_ID'],
        training_plan_sha256=training['identity_sha256'],live_training_GPU='6957373',paths=paths,
        labels=['Augmentation baseline','Uniform Memory','v29 direct-head auxiliary','v30 visual auxiliary route'],
        allowed_steps=[500,1000,2000,2500,3500],fixed_endpoint=5000,
        measured_validation_steps=[0,500,1000,2000,2500,3500,5000],windows=20,episodes=10,
        candidate_selection='Adaptive development experiment; monitoring never chooses a different checkpoint or hyperparameter',
        evidence='Actual retained update prefixes and standalone measured validation JSON; every aggregate rechecked against its JSONL',
        no_interpolation=True,no_new_model_forward=True,new_GPU_jobs=0,new_rollouts=0,
        limits='Auxiliary own-clean targets move with the model; consistency is not accuracy or success. Independent142 validation and fixed40 control remain necessary.',
        goal_achieved=False,sources=sources)
    plan['identity_sha256'] = digest(plan)
    with (EV/'source_plan.json').open('x') as stream:json.dump(plan,stream,indent=2)
    proof = dict(passed=True,CPU_job=os.environ['SLURM_JOB_ID'],source_plan_sha256=plan['identity_sha256'],
        measured16_source_used=True,aggregate_without_samples_supported=True,
        wrong_metric_and_step_rejected=True,wrong_window_identity_rejected=True,
        teacher_targets_not_recomputed=True,model_updates=0,rollouts=0,Torch_imported=False)
    with (EV/'CPU_preflight.json').open('x') as stream:json.dump(proof,stream,indent=2)
    print(proof,flush=True)


if __name__ == '__main__': main()
