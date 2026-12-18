import ast
import json
import os
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from v21.evaluation.preflight import function
from v26.evaluation.revision2.preflight import guard_test
from .common import HERE,BASE,ROOT,EV,REFERENCES,gate,read,sha,digest


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['SLURM_JOB_ID']
    plan,parent=gate();guard_test()
    sources=dict(plan['sources'])
    for p in list(HERE.glob('*.py'))+list(HERE.glob('*.sbatch')):
        if p.suffix=='.py':ast.parse(p.read_text(),filename=str(p))
        sources[str(p.relative_to(ROOT))]=sha(p)
    for p in [ROOT/'alignment/v26/evaluation/revision2/start_guard.py',ROOT/'alignment/v26/evaluation/revision2/preflight.py']:
        sources[str(p.relative_to(ROOT))]=sha(p)
    path=ROOT/'alignment/v7/evaluate.py';nodes=ast.parse(path.read_text()).body
    node=next(n for n in nodes if isinstance(n,ast.FunctionDef) and n.name=='evaluate_model')
    native=''.join(path.read_text().splitlines(keepends=True)[node.lineno-1:node.end_lineno])
    adapt=function(ROOT/'alignment/v18/evaluation/evaluator.py','adapt_native_source')
    shard=function(ROOT/'alignment/v18/evaluation_sharded/evaluator.py','adapt_shard_source');ast.parse(shard(adapt(native)))
    own=ast.parse((HERE/'evaluator.py').read_text())
    run=next(n for n in own.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    assignment=next(n for n in run.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='source' for t in n.targets))
    assert ast.unparse(assignment.value)=='adapt_shard_source(adapt_native_source(inspect.getsource(native.evaluate_model)))'
    from v13.orchestration.audit import audit_case,paired
    from v21.evaluation.common import selected_plan
    old=selected_plan();assert old['cases']==parent['evaluation_cases']
    references=read(REFERENCES);values={}
    for row in references['records']:
        assert sha(row['metadata'])==row['metadata_sha256']
        model=next(m for m in old['models'] if m['mode']==row['mode']);case=next(c for c in old['cases'] if c['case_id']==row['case_id'])
        _,value=audit_case(old,model,Path(row['metadata']).parents[2],case)
        values[row['setting'],row['case_id']]=value;canonical=references['canonical_starts'][row['case_id']]
        assert value['inputs']==canonical['first_input'] and np.array_equal(value['state'],np.load(canonical['initial_state']))
    assert len(values)==80
    for case in old['cases']:paired(values['background_aug',case['case_id']],values['uniform_memory',case['case_id']],case,'background_aug')
    # Preserve original four-case shard order; all40 outcomes included for both arms.
    inherited=read(ROOT/'alignment/v26/evaluation/revision2/evidence/source_plan.json')['shards']
    assert len({c for s in inherited for c in s['case_ids']})==40
    source=dict(state='locked_full_action80_native_development',created_UTC=datetime.now(timezone.utc).isoformat(),
        training_plan_sha256=plan['identity_sha256'],cases_sha256=parent['evaluation_cases_sha256'],
        references_sha256=sha(REFERENCES),new_rollouts=80,reused_reference_rollouts=80,
        models=[dict(mode=m,seed=0,step=5000) for m in parent['modes']],shards=inherited,
        comparison_priority=plan['replication_priority'],
        primary='full Memory vs full Aug; old LoRA arms secondary freeze-range controls',
        endpoint_selection='fixed5000, no result-based checkpoint/case selection',
        formal_or_reserved=False,goal_achieved=False,sources=sources)
    source['identity_sha256']=digest(source)
    with (EV/'source_plan.json').open('x') as f:json.dump(source,f,indent=2)
    proof=dict(passed=True,CPU_job=os.environ['SLURM_JOB_ID'],source_plan_sha256=source['identity_sha256'],
        original80_readonly_audited=True,all40_reference_starts_exact=True,
        actual_native_body_unmodified=True,adversarial_start_guard_tests_passed=True,
        guard_no_outcome_selection_no_RNG=True,new_rollouts=0,new_GPU_jobs=0)
    with (EV/'CPU_preflight.json').open('x') as f:json.dump(proof,f,indent=2)
    print(proof,flush=True)


if __name__=='__main__':main()
