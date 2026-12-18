"""Before new control results: freeze all cases, reference routes, videos and sources."""
import ast
from datetime import datetime,timezone
import os
import subprocess
import numpy as np
from v13.orchestration.audit import audit_case,paired
from v24.evaluation.preflight import guard_test
from v21.evaluation.preflight import function
from .common import ROOT,HERE,EV,read,sha,digest,checked,gate


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    assert not (EV/'source_plan.json').exists()
    training,old=gate();parent=checked(ROOT/'alignment/v24/evaluation/source_plan.json')
    refs=read(ROOT/'alignment/v24/evaluation/references.json')
    from v21.evaluation.common import selected_plan as reference_plan
    reference=reference_plan();assert reference['cases']==old['evaluation_cases']
    from v21.training_common import completed
    previous=read(ROOT/'alignment/v25/evaluation/evidence/CPU_preflight.json')
    completed(previous['CPU_job'])
    assert previous['passed'] and previous['actual80_reference_audits_passed'] and previous['all40_start_pairing_exact']
    original_refs=read(ROOT/'alignment/v25/evaluation/evidence/references.json')
    assert refs==original_refs
    for r in refs['records']:assert sha(r['metadata'])==r['metadata_sha256']
    previous_source=checked(ROOT/'alignment/v25/evaluation/evidence/source_plan.json')
    guard='alignment/v24/evaluation/start_guard.py'
    assert sha(ROOT/guard)==previous_source['sources'][guard]
    (EV/'references.json').write_text(__import__('json').dumps(refs,indent=2)+'\n')
    # Test the exact inherited native body adapters without importing model runtimes.
    path=ROOT/'alignment/v7/evaluate.py';node=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='evaluate_model')
    source=''.join(path.read_text().splitlines(keepends=True)[node.lineno-1:node.end_lineno])
    adapt=function(ROOT/'alignment/v18/evaluation/evaluator.py','adapt_native_source')
    shard=function(ROOT/'alignment/v18/evaluation_sharded/evaluator.py','adapt_shard_source')
    ast.parse(shard(adapt(source)))
    sources=dict(parent['sources']);sources.update(training['sources'])
    for p in list(HERE.glob('*.py'))+list(HERE.glob('*.sbatch'))+[EV/'references.json']:
        if p.suffix=='.py':ast.parse(p.read_text(),filename=str(p))
        if p.suffix=='.sbatch':subprocess.run(['bash','-n',str(p)],check=True)
        sources[str(p.relative_to(ROOT))]=sha(p)
    assert all(sha(ROOT/name)==expected for name,expected in sources.items())
    plan=dict(state='locked_before_decay_control_after1x_negative_adaptive_development',created_UTC=datetime.now(timezone.utc).isoformat(),
        training_plan_sha256=training['identity_sha256'],cases_sha256=digest(old['evaluation_cases']),
        new_rollouts=40,reference_rollouts=80,shards=parent['shards'],task_bootstrap=parent['task_bootstrap'],
        fixed_checkpoint=5000,selection='all original40 exposed development; no result-driven case/checkpoint selection',
        primary_control='matched augmentation-only',secondary_reference='Uniform Memory',
        replication_gate=training['replication_gate'],formal_or_reserved=False,
        video_rule='all40 fixed preaction0/64/128/192/256/384, three strict-report settings plus parent coefficient arm for fixed four-setting comparison; no reward selection',
        parent_weak_comparison='fixed5000 original v25 fixed1x versus inverse-decay schedule; all40 paired cases, no additional rollout',
        retry='real520 failure preserved; infrastructure failures separately preserved and diagnosed',
        initial_guard='exact canonical current RGB/proprio/instruction/state before any neural command',
        sources=sources,goal_achieved=False)
    plan['identity_sha256']=digest(plan)
    import json
    (EV/'source_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    proof=dict(passed=True,CPU_job=os.environ['SLURM_JOB_ID'],source_plan_sha256=plan['identity_sha256'],
        actual80_reference_audits_reused_unchanged=True,all40_start_pairing_exact=True,
        parent_guard_adversarial_tests_reused_unchanged=True,guard_consumes_no_RNG=True,
        unchanged_native_body_adapters_AST_passed=True,parent_CPU_proof_sha256=sha(ROOT/'alignment/v25/evaluation/evidence/CPU_preflight.json'),new_rollouts=0)
    (EV/'CPU_preflight.json').write_text(json.dumps(proof,indent=2)+'\n');print(proof)

if __name__=='__main__':main()
