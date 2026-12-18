"""Freeze the exact two checkpoints, twenty old training windows and all metrics."""
import ast
import datetime
import json
import math
import os
import subprocess
from .common import HERE, ROOT, read, sha, digest, checked, completed


def main():
    from v30.training_common import training_gate
    training, old = training_gate()
    source = read(ROOT / 'alignment/v30/evidence/plan.json')
    admission_path = ROOT / 'alignment/v30/evidence/full_admission.json'
    admission = read(admission_path)
    assert admission['passed'] and len(admission['runs']) == 1
    completed(admission['CPU_job'])
    control_path = ROOT / 'alignment/v30/evaluation/evidence/summary.json'
    control = read(control_path)
    assert control['new_valid_trials'] == 40
    completed(control['CPU_job'])
    reviews_path = ROOT / 'alignment/v30/video_review1/evidence/actual_AI_case_reviews.json'
    reviews = read(reviews_path)
    assert reviews['actual_unique_case_images'] == 40 and all(c['actually_AI_viewed'] for c in reviews['cases'])
    from v16.data import Windows
    data = Windows('train')
    samples = []
    for spec in source['samples']:
        item = data.get(spec['training_source_index'])
        assert item['key'] == spec['sample'] and item['task_index'] == spec['task_index']
        assert item['split'] == 'train'
        samples.append(dict(spec, episode_index=item['episode_index'], instruction=item['current'].instruction,
                            future_video_loss_available=bool(item['future_valid'].all())))
    assert len(samples) == 20 and len({s['task_index'] for s in samples}) == 10
    assert len({s['sample'] for s in samples}) == 20
    import torch
    from v23.diagnostics.gradient_contract.algebra import add, statistics
    x = torch.tensor([1., -2., 3.], requires_grad=True)
    a, b = .5 * x.square().sum(), -.25 * x.square().sum()
    ga = torch.autograd.grad(a, x, retain_graph=True)
    gb = torch.autograd.grad(b, x, retain_graph=True)
    together = torch.autograd.grad(a+b, x)
    assert torch.equal(add(ga, gb)[0], together[0])
    assert math.isclose(statistics(ga, gb)['cosine'], -1., rel_tol=1e-12)
    assert statistics(ga, (None,))['cosine'] is None
    assert statistics((None,), gb)['auxiliary_to_reference_ratio'] is None
    assert statistics((None,), (None,))['negative_dot'] is None
    tree = ast.parse((HERE / 'run.py').read_text())
    forbidden = {'backward', 'step', 'predict_action', 'evaluate_model', 'run_trial'}
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in forbidden]
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'optimizer']
    endpoint = admission['runs'][0]
    assert sha(endpoint['checkpoint']) == endpoint['checkpoint_sha256']
    sources = dict(training['sources'])
    paths = list(HERE.glob('*.py')) + list(HERE.glob('*.sbatch'))
    paths += [ROOT/'alignment/v30/evaluation/evaluator.py', ROOT/'alignment/v21/evaluation/evaluator.py',
              ROOT/'alignment/v23/diagnostics/gradient_contract/algebra.py', admission_path, control_path, reviews_path,
              ROOT/'alignment/v30/outputs/mechanism_attempt0/GPU_result.json',
              ROOT/'alignment/v30/evidence/mechanism_admission.json']
    for path in paths:
        if path.suffix == '.py': ast.parse(path.read_text(), filename=str(path))
        if path.suffix == '.sbatch': subprocess.run(['bash', '-n', str(path)], check=True)
        sources[str(path.relative_to(ROOT))] = sha(path)
    plan = dict(state='frozen_before_new_target_specific_gradient_measurements',
        created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(), CPU_preflight_job=os.environ['SLURM_JOB_ID'],
        v30_training_plan_sha256=training['identity_sha256'], v30_full_admission_sha256=sha(admission_path),
        models=[dict(key='C0', step=0, checkpoint=None, checkpoint_sha256=None),
                dict(key='v30_05000', step=5000, checkpoint=endpoint['checkpoint'], checkpoint_sha256=endpoint['checkpoint_sha256'])],
        samples=samples, selected_unique_episodes=len({s['episode_index'] for s in samples}),
        selection='Exact existing v29/v30 twenty training-only mechanism windows, two original augmentation branches per dataset task; never choose by development outcomes',
        groups=dict(video_LoRA=224, readers=48, action_LoRA=64, shared_representation=272, all336=336),
        references=['half_clean_plus_half_augmented_action', 'action_plus_available_video'],
        metrics=['reference_norm','auxiliary_norm','dot','cosine','auxiliary_to_reference_ratio','negative_dot'],
        auxiliary='Own detached clean four-step preclip normalized native action versus perturbed student; actual v30 auxiliary direct64 head gradients disabled, memory remains differentiable',
        alignment_weight=training['alignment_weight'],
        precision='Actual lambda is multiplied before autograd through native BF16 graph; separately computed loss-component vectors, CPU FP64 dot/norm; not exact summed backward, clip or AdamW attribution',
        zero_norm='Undefined cosine, ratio and conflict stay null, never replaced with zero',
        video_loss='Original clean future videoFM only when all future labels valid; otherwise video component absent, not imputed measurements',
        seeds=dict(video='100000+training_source_index', action_sample='100001+training_source_index',
                   action_FM='native set_action_noise(training_source_index)', video_FM='110000+training_source_index'),
        C0_reuse='Forward losses and unweighted routed gradient norms crosschecked against completed v30 mechanism; only missing directions/video references are new',
        read_only='No optimizer created/updated, no rollout; strict336 values plus allparameter identity/version/requires_grad, all modes/hooks/RNG/cache restoration',
        inference='No change; training-mode local supervised gradients, not closed-loop actions or causal control benefit',
        next_training='Not selected or scheduled by this diagnostic; no automatic weight increase/teacher/head/LR change',
        GPU_hours_soft_cap=None, new_training_models=0, new_optimizer_updates=0, new_rollouts=0,
        formal_or_reserved=False, goal_achieved=False, sources=sources)
    plan['identity_sha256'] = digest(plan)
    with (HERE/'evidence/plan.json').open('x') as f: json.dump(plan, f, indent=2); f.write('\n')
    checked(HERE/'evidence/plan.json')
    proof = dict(passed=True, CPU_job=os.environ['SLURM_JOB_ID'], plan_sha256=plan['identity_sha256'],
        actual_CPU_gradient_sum_negative_dot_and_zero_norm_tests=True, no_optimizer_or_rollout_calls=True,
        existing_twenty_training_windows_fixed=True, completed_v30_all40_AI_review_checked=True,
        new_GPU_jobs=0, new_rollouts=0)
    with (HERE/'evidence/CPU_qualification.json').open('x') as f: json.dump(proof,f,indent=2); f.write('\n')
    print(json.dumps(proof), flush=True)


if __name__ == '__main__': main()
