"""CPU checks specific to the new fourth-cell binding and old-result reuse.

Temporary malformed bindings exercise rejection paths only. They never appear
in an experiment output directory and are not model or rollout evidence.
"""
import datetime
import difflib
import json
import os
import tempfile
from pathlib import Path
import sys
from v15.evaluation import common
from v15.prepare_training import ROOT,BASE,PARENT,MODES,sha,digest,read


def main():
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan=common.protocol();target=Path(__file__).with_name('evaluation_readiness.json')
    assert not target.exists()
    assert not (BASE/'evaluation/binding.json').exists(),'Run pre-binding checks before new policy evaluation'
    try:common.selected_plan()
    except FileNotFoundError:pass
    else:raise AssertionError('Unbound checkpoint was accepted')
    assert 'torch' not in sys.modules
    rejected=[];old_here=common.HERE
    try:
        with tempfile.TemporaryDirectory(prefix='v15_binding_rejection_') as temp:
            common.HERE=Path(temp)
            value=dict(protocol_sha256='wrong protocol',model={'mode':MODES[0]})
            value['identity_sha256']=digest(value)
            (common.HERE/'binding.json').write_text(json.dumps(value))
            try:common.selected_plan()
            except AssertionError:rejected.append('wrong_protocol_even_with_self_consistent_binding_hash')
            else:raise AssertionError('Wrong protocol accepted')
            value['protocol_sha256']=plan['identity_sha256']
            (common.HERE/'binding.json').write_text(json.dumps(value))
            try:common.selected_plan()
            except AssertionError:rejected.append('modified_binding_with_stale_hash')
            else:raise AssertionError('Changed binding accepted')
    finally:common.HERE=old_here
    assert 'torch' not in sys.modules
    # The proven parent evaluator must differ only in plan/runtime namespace,
    # output provenance and audit filename. Native policy/renderer body stays exact.
    old=(PARENT/'evaluation/evaluator.py').read_text();new=(BASE/'evaluation/evaluator.py').read_text()
    expected=old.replace('from v14.driver import configure','from v15.driver import configure').replace('v14','v15')
    expected=expected.replace('v15 new-native-domain, matched background augmentation/readout, single-seed exposed development',
        'v15 native photometric plus existing readout; missing factorial cell; exposed development only')
    assert new==expected,'Unexpected native evaluation behavior change'
    (target.parent/'evaluator_namespace_diff.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='frozen parent evaluator',tofile='v15 evaluator')))
    # Audit existing records with THEIR original model/source contracts. Never
    # relabel an old trial as using the new v15 checkpoint/protocol.
    import numpy as np
    from v14.evaluation_overlap.common import execution_view
    from v13.orchestration.audit import audit_case,paired
    parent=execution_view(require_all=True);proof=read(PARENT/'evaluation_overlap/summary.json')
    assert sha(PARENT/'evaluation_overlap/summary.json')==plan['parent_result_sha256']
    assert plan['evaluation_cases']==parent['cases']
    assert plan['evaluation_cases_sha256']==parent['cases_sha256']
    assert proof['valid_trials']==120
    for path,expected_sha in proof['metadata_sha256'].items():assert sha(path)==expected_sha
    values={};audited=0
    for model in parent['models']:
        mode=model['mode'];out=PARENT/'outputs/native_eval2000_attempt0'/mode/'seed0'
        for case in parent['cases']:
            row,value=audit_case(parent,model,out,case)
            assert row['reset_cache_RNG_actions_verified']
            values[mode,case['case_id']]=value;audited+=1
    A,B,C=[m['mode'] for m in parent['models']]
    for case in parent['cases']:
        paired(values[A,case['case_id']],values[B,case['case_id']],case,A)
        paired(values[B,case['case_id']],values[C,case['case_id']],case,B)
    result=dict(passed=True,checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        CPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],source_sha256=sha(__file__),
        unbound_checkpoint_rejected_before_Torch=True,malformed_bindings_rejected=rejected,
        temporary_rejection_test_files='deleted with temporary directory, never experiment outputs',
        evaluator_changes_limited_to_namespace_and_provenance=True,reused_records_audited=audited,
        original_contracts_preserved=True,fixed40_initial_physics_and_inputs_paired=True,
        new_policy_rollouts=0,new_GPU_measurements=0,
        pending='Actual fixed2000 restoration and GPU IPC equivalence remain mandatory in the native evaluator')
    assert audited==120
    target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
