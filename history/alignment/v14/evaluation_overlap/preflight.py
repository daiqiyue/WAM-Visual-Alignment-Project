"""Actual CPU tests of fixed-case fidelity, binding rejection and wrapper scope."""
import ast
import datetime
import json
import os
import subprocess
import sys
from .common import HERE, BASE, MODES, protocol, original_protocol, model_for


def main():
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan=protocol();parent=original_protocol()
    assert plan['cases']==parent['cases'] and len(plan['cases'])==40
    assert len({c['case_id'] for c in plan['cases']})==40
    assert sum(c['suite']=='clean' for c in plan['cases'])==10
    assert all(m['step']==2000 and m['training_seed']==0 for m in plan['models'])
    rejected=[]
    for mode in MODES:
        try:model_for(mode)
        except FileNotFoundError:rejected.append(mode)
        else:raise AssertionError('No binding should exist before activation')
    assert len(rejected)==3 and 'torch' not in sys.modules
    for source in HERE.glob('*.py'):ast.parse(source.read_text())
    for source in HERE.glob('*.sbatch'):subprocess.run(['bash','-n',str(source)],check=True)
    assert not (BASE/'evaluation/jobs.json').exists() and not (BASE/'outputs/native_eval2000_attempt0').exists()
    from v14.evaluation import evaluator as legacy
    from .evaluator import run
    original_run=legacy.run;original_plan=legacy.selected_plan
    functions=(legacy.runtime,legacy.checked_load,legacy.write,legacy.native.evaluate_model)
    captures=[]
    def capture(mode,resume=False):
        captures.append((mode,resume))
        assert functions==(legacy.runtime,legacy.checked_load,legacy.write,legacy.native.evaluate_model)
        assert legacy.selected_plan is not original_plan
    try:
        legacy.run=capture
        run(MODES[0],resume=False);run(MODES[1],resume=True)
    finally:legacy.run=original_run;legacy.selected_plan=original_plan
    assert captures==[(MODES[0],False),(MODES[1],True)]
    result=dict(passed=True,checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),CPU_job=os.environ['SLURM_JOB_ID'],
                protocol_sha256=plan['identity_sha256'],source_files=len(plan['sources']),fixed40_cases_exact=True,
                original_case_hash=parent['cases_sha256'],unbound_model_rejected_before_Torch=rejected,
                legacy_policy_runtime_load_write_and_renderer_functions_unchanged=True,wrapper_arguments_exact=True,
                Python_and_shell_syntax_passed=True,new_GPU_measurements=0,new_policy_rollouts=0,
                scope='CPU control-flow/source tests only; actual GPU exact restore and IPC transport remain required before cases')
    (HERE/'CPU_preflight.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
