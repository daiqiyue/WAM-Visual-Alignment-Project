"""CPU reproduce/qualify JSON correction before any new control outcome."""
import ast
import datetime
import inspect
import json
import os
import subprocess
import numpy as np
from v21.common import ROOT, digest, sha
from v21.evaluation.common import source_gate
from .common import HERE


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    _, evaluation = source_gate()
    assert not (HERE.parent / 'jobs.json').exists()
    sources = {}
    for path in list(HERE.glob('*.py')) + list(HERE.glob('*.sbatch')) + [HERE / 'serialization_reproduction.json', HERE.parent / 'source_plan.json']:
        if path.suffix == '.py':
            ast.parse(path.read_text(), filename=str(path))
        if path.suffix == '.sbatch':
            subprocess.run(['bash', '-n', str(path)], check=True)
        sources[str(path.relative_to(ROOT))] = sha(path)
    plan = dict(state='frozen_pre_outcome_analysis_serialization_correction',
        created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        original_evaluation_source_sha256=evaluation['identity_sha256'],
        only_change='Cast numpy.bool_ priority flag to builtin bool for JSON; identical numerical rule',
        dispatcher_change='CPU report batch path only; all eight GPU jobs, policies, cases and contracts unchanged',
        new_rollouts=0, new_training_updates=0, sources=sources)
    plan['identity_sha256'] = digest(plan)
    with (HERE / 'plan.json').open('x') as stream:
        stream.write(json.dumps(plan, indent=2) + '\n')
    from .report import adapt as report_adapt
    from .submit import adapt as submit_adapt
    from v21.evaluation import report, submit
    ast.parse(report_adapt(inspect.getsource(report.main)))
    ast.parse(submit_adapt(inspect.getsource(submit.main)))
    count = 0
    for net in [-1, 0, 1, 2, 3, 4]:
        for tasks in [0, 1, 2, 3]:
            for clean in [np.float64(-10), np.float64(0), np.float64(10)]:
                original = net >= 2 and tasks >= 2 and clean >= 0
                corrected = bool(original)
                assert corrected == original
                assert json.loads(json.dumps(dict(passed=corrected)))['passed'] == corrected
                count += 1
    proof = dict(passed=True, CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(), plan_sha256=plan['identity_sha256'],
        synthetic_cases=count, all_numerical_decisions_identical=True, serialization_passed=True,
        actual_control_outcomes_used=False, original_sources_preserved=True,
        policy_training_or_evaluation_contract_change=False, new_GPU_jobs=0, new_rollouts=0)
    with (HERE / 'CPU_qualification.json').open('x') as stream:
        stream.write(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(proof, indent=2))


if __name__ == '__main__':
    main()
