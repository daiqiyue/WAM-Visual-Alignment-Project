"""Freeze downstream sources without changing the original127 training sources."""
import ast
import datetime
from .common import HERE, BASE, ROOT, read, sha, digest, verify_plan, write_new


def main():
    parent = verify_plan(BASE / 'evidence/plan.json')
    sources = dict(parent['sources'])
    for path in list(HERE.glob('*.py')) + list(HERE.glob('*.sbatch')):
        if path.suffix == '.py': ast.parse(path.read_text(), filename=str(path))
        sources[str(path.relative_to(ROOT))] = sha(path)
    plan = dict(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                training_plan_sha256=parent['identity_sha256'], sources=sources,
                reference_trials=60, maximum_new_trials=30, expected_pairings=60,
                case_selection='same exact30 cases, compare both completed1000 references without rerunning them',
                comparison_primary='calibrated versus original0.1 action-readout alignment',
                comparison_secondary='calibrated versus memory alignment',
                descriptive_task_bootstrap=dict(seed=20261108, samples=20000),
                GPU_budget_authorization='required; this CPU freeze is not permission',
                actual_policy_evaluation='NOT RUN')
    plan['identity_sha256'] = digest(plan)
    write_new(HERE / 'evidence/pipeline_plan.json', plan)
    print(dict(sources=len(sources), pipeline=plan['identity_sha256'], GPU_authorized=False))


if __name__ == '__main__': main()
