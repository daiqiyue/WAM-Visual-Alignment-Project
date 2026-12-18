"""Pre-lock40 cases and all evaluation source; no model binding before admission."""
import ast
import datetime
import json
from .common import ROOT,BASE,HERE,read,sha,digest


def main():
    target=HERE/'source_plan.json';assert not target.exists() and not (HERE/'binding.json').exists()
    training=read(BASE/'training_plan.json');parent=read(ROOT/'alignment/v19/evaluation/source_plan.json')
    assert digest({k:v for k,v in training.items() if k!='identity_sha256'})==training['identity_sha256']
    assert digest({k:v for k,v in parent.items() if k!='identity_sha256'})==parent['identity_sha256']
    sources=dict(parent['sources'])
    for name,value in training['sources'].items():
        if name in sources:assert sources[name]==value,name
        sources[name]=value
    paths=list(HERE.glob('*.py'))+list(HERE.glob('*.sbatch'))+[BASE/'training_plan.json']
    for path in paths:
        if path.suffix=='.py':ast.parse(path.read_text(),filename=str(path))
        name=str(path.relative_to(ROOT));sources[name]=sha(path)
    assert all(sha(ROOT/name)==value for name,value in sources.items())
    policy=read(ROOT/'alignment/v19/next_decision_policy.json')
    plan=dict(state='locked40_exposed_development_before_any_new_C0_target_control_outcome',
        created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),training_plan_sha256=training['identity_sha256'],
        cases_sha256=training['evaluation_cases_sha256'],shards=parent['shards'],new_rollouts=40,
        reused_controls=dict(v16_moving_Memory=40),selection='fixed5000 model only, same original40 cases and four shards; no outcome-selected checkpoint',
        comparisons=['fixed C0 target vs unchanged moving-clean Memory, same336 tensors and all native objectives'],
        task_bootstrap=parent['task_bootstrap'],actual_render_probe_reused=parent['actual_render_probe_reused'],
        case_policy_failures='retain every real520_step_limit; infrastructure failures separate, never rerun policy failures to improve score',
        development_replication_trigger=policy['replication_trigger'],
        decision_scope='Same pre-score >=3 netOOD successes, >=2 net-positive tasks, clean>=matched9/10 triggers replication priority only; not significance or goal completion. Otherwise diagnose before one next controlled change, no auto extra steps/seeds.',
        final_or_reserved=False,sources=sources)
    plan['identity_sha256']=digest(plan)
    with target.open('x') as stream:stream.write(json.dumps(plan,indent=2)+'\n')
    print(json.dumps(dict(state=plan['state'],source_files=len(sources),identity_sha256=plan['identity_sha256'],new_rollouts=40)))


if __name__=='__main__':main()
