"""Execute frozen original report with one explicit boolean serialization cast."""
import inspect
import json
import os
from v21.evaluation import report as native
from .common import HERE, gate, sha


def adapt(source):
    old = "passed = net >= rule['minimum_net_OOD_gains'] and len(result['net_positive_tasks']) >= rule['minimum_net_positive_tasks'] and clean['difference_pp'] >= 0"
    assert source.count(old) == 1
    return source.replace(old, 'passed = bool(' + old[len('passed = '):] + ')')


def main():
    plan = gate()
    source = adapt(inspect.getsource(native.main))
    namespace = dict(vars(native))
    exec(compile(source, 'v21_report_numpy_bool_JSON_cast_only', 'exec'), namespace)
    namespace['main']()
    result = dict(passed=True, CPU_job=os.environ['SLURM_JOB_ID'],
        analysis_plan_sha256=plan['identity_sha256'], original_policy_evaluation_source_sha256=plan['original_evaluation_source_sha256'],
        summary_sha256=sha(HERE.parent / 'summary.json'),
        correction='Serialization only: builtin bool instead of numpy.bool_; no outcome/numerical-rule change',
        new_training_updates=0, new_rollouts=0)
    with (HERE / 'completed_analysis.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
