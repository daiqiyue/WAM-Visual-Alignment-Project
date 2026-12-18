"""Guard correction applies canonical overlay to new v21 models only."""
import inspect
import json
import os
from pathlib import Path
from v21.common import read, sha, checked
from v21.evaluation.recovery2 import report as original

HERE = Path(__file__).resolve().parent


def adapt(source):
    old = "        slot = overrides.get((spec['mode'], case['case_id']))"
    assert source.count(old) == 1
    return source.replace(old, old + " if selected['identity_sha256'] == plan['training_plan_sha256'] else None")


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    plan = checked(HERE / 'plan.json')
    proof = read(HERE / 'CPU_qualification.json')
    assert proof['passed'] and proof['plan_sha256'] == plan['identity_sha256']
    from v21.training_common import completed
    completed(proof['CPU_job'])
    source = adapt(inspect.getsource(original.main))
    namespace = dict(vars(original))
    exec(compile(source, 'CPU_only_new_v21_case_router_guard_no_statistical_change', 'exec'), namespace)
    namespace['main']()
    record = dict(passed=True, CPU_job=os.environ['SLURM_JOB_ID'],
        analysis_plan_sha256=plan['identity_sha256'],
        summary_sha256=sha(HERE.parents[1] / 'summary.json'),
        correction='Canonical override only for original v21 training identity; v16 references read their own unchanged data',
        policy_change=False, new_training_updates=0, new_rollouts=0)
    with (HERE / 'completed_analysis.json').open('x') as stream:
        stream.write(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__': main()
