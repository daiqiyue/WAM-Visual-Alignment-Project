"""CPU real80 reference audit; adversarial guard and exact native-body adapter tests."""
import ast
import datetime
import json
import os
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import numpy as np
from v21.evaluation.preflight import function
from .common import ROOT, HERE, read, sha, source_gate
from .start_guard import guarded_policy, first_input, CanonicalStartMismatch


def guard_test():
    class Fake:
        def __init__(self): self.calls=0; self.dest=None; self.delegate_calls=0
        def action(self, current, seed):
            self.delegate_calls+=1; self.calls+=1; return ('native',seed)
    current=SimpleNamespace(image=np.zeros((4,4,3),dtype=np.uint8),wrist_image=np.ones((4,4,3),dtype=np.uint8),
                            proprio=np.zeros(8,dtype=np.float32),instruction='fixed current observation')
    with tempfile.TemporaryDirectory() as temporary:
        root=Path(temporary); dest=root/'case'; dest.mkdir()
        expected_state=root/'reference.npy'; np.save(expected_state,np.arange(7,dtype=np.float64))
        state=dest/'initial_sim_state.npy'; np.save(state,np.arange(7,dtype=np.float64))
        expected={'case':dict(first_input=first_input(current),initial_state=str(expected_state),metadata='fixed_reference')}
        Policy=guarded_policy(Fake,expected); policy=Policy(); policy.dest=dest
        before=(random.getstate(),np.random.get_state())
        assert policy.action(current,7)==('native',7) and policy.delegate_calls==policy.calls==1
        after=(random.getstate(),np.random.get_state())
        assert before[0]==after[0] and before[1][0]==after[1][0]
        assert np.array_equal(before[1][1],after[1][1]) and before[1][2:]==after[1][2:]
        for kind in ['RGB','physics']:
            policy=Policy(); policy.dest=dest
            current.image.fill(1 if kind=='RGB' else 0)
            np.save(state,np.arange(7,dtype=np.float64)+(1 if kind=='physics' else 0))
            try: policy.action(current,7)
            except CanonicalStartMismatch: pass
            else: raise AssertionError('Noncanonical start was not rejected')
            assert policy.calls==policy.delegate_calls==0
            proof=read(dest/'canonical_start_guard.json')
            assert not proof['passed'] and proof['before_first_policy_action'] and not proof['policy_outcome_consulted']
            assert not (dest/'action_trace.jsonl').exists()
        current.image.fill(0);np.save(state,np.arange(7,dtype=np.float64))
        policy=Policy(); policy.dest=None
        assert policy.action(current,7)==('native',7), 'Native transport precheck must remain usable before any trial'


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    training, old, source=source_gate()
    target=HERE/'CPU_preflight.json'; assert not target.exists()
    guard_test()
    path=ROOT/'alignment/v7/evaluate.py'
    node=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='evaluate_model')
    native=''.join(path.read_text().splitlines(keepends=True)[node.lineno-1:node.end_lineno])
    adapt=function(ROOT/'alignment/v18/evaluation/evaluator.py','adapt_native_source')
    shard=function(ROOT/'alignment/v18/evaluation_sharded/evaluator.py','adapt_shard_source')
    ast.parse(shard(adapt(native)))
    own=ast.parse((HERE/'evaluator.py').read_text())
    run=next(n for n in own.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    assignment=next(n for n in run.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='source' for t in n.targets))
    assert ast.unparse(assignment.value)=='adapt_shard_source(adapt_native_source(inspect.getsource(native.evaluate_model)))'
    factory=function(HERE/'evaluator.py','runtime')
    from .common import BASE
    factory.__globals__.update(old_runtime=lambda *args:SimpleNamespace(initialization={'old_native':'retained'}),
        read=read,BASE=BASE,original_write=lambda *args:None)
    fake=factory(Path('/tmp/v23_CPU_factory_no_model_write'), 'native_official_memory')
    assert fake.initialization==dict(old_native='retained',experiment='v23_time_balanced_action_gradient_memory',
        v23_plan_sha256=training['identity_sha256'],alignment_weighting=training['only_new_factor'])
    from v13.orchestration.audit import audit_case,paired
    from v21.evaluation.common import selected_plan as reference_plan
    reference=reference_plan(); assert reference['cases']==old['evaluation_cases']
    refs=read(HERE/'references.json'); values={}
    for row in refs['records']:
        assert sha(row['metadata'])==row['metadata_sha256']
        model=next(m for m in reference['models'] if m['mode']==row['mode'])
        case=next(c for c in reference['cases'] if c['case_id']==row['case_id'])
        _, value=audit_case(reference,model,Path(row['metadata']).parents[2],case)
        values[row['setting'],row['case_id']]=value
        canonical=refs['canonical_starts'][row['case_id']]
        assert value['inputs']==canonical['first_input']
        assert np.array_equal(value['state'],np.load(canonical['initial_state']))
    assert len(values)==80
    for case in reference['cases']:
        paired(values['background_aug',case['case_id']],values['uniform_memory',case['case_id']],case,'background_aug')
    from v22.evaluation.common import selected_plan as global_plan
    previous=global_plan();assert previous['cases']==old['evaluation_cases']
    assert len(refs['diagnostic_v22_records'])==40
    for record in refs['diagnostic_v22_records']:
        assert sha(record['metadata'])==record['metadata_sha256']
        case=next(c for c in previous['cases'] if c['case_id']==record['case_id'])
        _,value=audit_case(previous,previous['models'][0],Path(record['metadata']).parents[2],case)
        paired(values['background_aug',case['case_id']],value,case,'background_aug')
    proof=dict(passed=True,CPU_job=os.environ['SLURM_JOB_ID'],checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_plan_sha256=source['identity_sha256'], training_plan_sha256=training['identity_sha256'],
        reused_valid_reference_trials=80, all40_reference_inputs_and_physics_exact=True,
        actual_v21_R2_reference_paths_respected=True, guard_rejects_RGB_and_physics_before_policy_action=True,
        valid_guard_delegates_native_once=True, guard_consumes_no_Python_or_Numpy_RNG=True,
        original_native_evaluation_body_unchanged=True, original_transport_precheck_preserved=True,
        exact_v23_factory_initialization_fields_CPU_checked=True,
        supplemental40_v22_global_reference_trials_CPU_audited=True,
        no_new_rollouts=True, no_new_GPU_jobs=True, formal_or_reserved=False)
    with target.open('x') as stream: stream.write(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof,indent=2))


if __name__=='__main__':main()
