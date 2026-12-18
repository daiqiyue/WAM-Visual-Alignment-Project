"""Freeze two-arm80-new/80-reused factorial evaluation before new control outcomes."""
import ast
import datetime
import json
import subprocess
from .common import ROOT, BASE, HERE, read, checked, sha, digest
from v21.training_common import source_gate as training_gate


def main():
    target = HERE / 'source_plan.json'
    assert not target.exists() and not (HERE / 'binding.json').exists()
    training = training_gate()
    parent = checked(ROOT / 'alignment/v20/retry1/evaluation/source_plan.json')
    assert parent['cases_sha256'] == training['evaluation_cases_sha256']
    sources = dict(parent['sources'])
    for name, value in training['sources'].items():
        if name in sources:
            assert sources[name] == value, name
        sources[name] = value
    paths = list(HERE.glob('*.py')) + list(HERE.glob('*.sbatch'))
    paths += [BASE / 'training_plan.json', ROOT / 'alignment/v20/retry1/evaluation/source_plan.json',
              ROOT / 'alignment/v16/evaluation/binding.json', ROOT / 'alignment/v16/evaluation/summary.json']
    for path in paths:
        if path.suffix == '.py':
            ast.parse(path.read_text(), filename=str(path))
        if path.suffix == '.sbatch':
            subprocess.run(['bash', '-n', str(path)], check=True)
        sources[str(path.relative_to(ROOT))] = sha(path)
    assert all(sha(ROOT / name) == value for name, value in sources.items())
    plan = dict(state='locked_before_any_new_v21_control_outcome',
        created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        training_plan_sha256=training['identity_sha256'], cases_sha256=training['evaluation_cases_sha256'],
        shards=parent['shards'], new_rollouts=80, reused_reference_rollouts=80, fixed_updates=5000,
        settings=['old_aug', 'old_memory', 'new_aug', 'new_memory'],
        reused_controls='Original v16 seed0 Aug40 + Memory40; read only, no rerun',
        selection='All original40 cases/model, fixed5000 checkpoint; no outcome or validation-selected checkpoint',
        primary_comparisons=['new_memory vs new_aug', 'new_aug vs old_aug', 'new_memory vs old_memory'],
        additional_comparisons='old_memory vs old_aug and descriptive2x2 interaction; not single-loss causal proof',
        replication_priority=training['replication_priority'], task_bootstrap=parent['task_bootstrap'],
        actual_render_probe_reused=parent['actual_render_probe_reused'],
        case_policy_failures='Retain every real520 step-limit failure; infrastructure errors separately, no success-selected retry',
        pairing='Same initial physics/first inputs and counter/cache/RNG rule; later physical trajectories naturally diverge',
        teacher_or_head_or_LR_or_weight_change=False,
        resource_policy='Eight one-H100 jobs may queue under actual ece/coe-ice QOS. No user GPU-hour soft cap.',
        formal_or_reserved=False, goal_achieved=False, sources=sources)
    plan['identity_sha256'] = digest(plan)
    with target.open('x') as stream:
        stream.write(json.dumps(plan, indent=2) + '\n')
    (HERE / 'jobs').mkdir(exist_ok=True)
    print(json.dumps({k: v for k, v in plan.items() if k != 'sources'}, indent=2))


if __name__ == '__main__':
    main()
