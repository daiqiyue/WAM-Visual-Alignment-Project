"""Freeze native layout/seed edits and real loss-head removal before any new rollout."""
import ast
import datetime
import json
import os
from .common import ROOT,BASE,HERE,source_gate,read


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    training,source=source_gate()
    check=read(HERE/'deployment_check_summary.json')
    assert check['status']=='completed_real_native_loss_head_removal_check' and len(check['models'])==2
    assert all(x['exact_saved_smoke_actions_after_removal'] and not x['online_teacher'] and not x['target_cache_loaded'] for x in check['models'])
    def function(path,name):
        tree=ast.parse(path.read_text());return next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name)
    a=function(ROOT/'alignment/v17/evaluation/evaluator.py','adapt_native_source')
    b=function(HERE/'evaluator.py','adapt_native_source')
    assert ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False)
    old=read(ROOT/'alignment/v16/training_plan.json');assert training['evaluation_cases']==old['evaluation_cases']
    assert len(training['evaluation_cases'])==40 and all(c['spec']['policy_seed']==7 for c in training['evaluation_cases'])
    path=HERE/'CPU_preflight.json';assert not path.exists()
    value=dict(passed=True,CPU_job=os.environ['SLURM_JOB_ID'],checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               training_plan_sha256=training['identity_sha256'],source_plan_sha256=source['identity_sha256'],
               native_body_layout_and_seed_adapter_AST_identical_to_v17=True,real_smoke_head_removal_passed_both=True,
               new_rollouts=0,expected_new_trials=80,old_reference_trials=80,training_seed=0,formal_or_reserved=False)
    path.write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value,indent=2))


if __name__=='__main__':main()
