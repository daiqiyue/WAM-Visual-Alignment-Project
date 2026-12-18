"""Reproduce the actual rename race and validate all four existing outcomes."""
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
from v33.common import ROOT,SHARED,sha,write
from .run import BASE,plan
from . import scan


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    p=plan()
    from v94_parallel_predictive_evaluation.budget import used_bytes as old_scan
    from v80_native7500_evaluation.evaluate import validate_result
    checks=[]
    with tempfile.TemporaryDirectory(prefix='v94_atomic_scan_') as tmp:
        root=Path(tmp);partial=root/'policy_timing.json.partial.123';final=root/'policy_timing.json'
        original=Path.lstat
        def racing(path,*args,**kwargs):
            if path==partial and partial.exists():partial.rename(final)
            return original(path,*args,**kwargs)
        partial.write_bytes(bytes(16384))
        with patch.object(Path,'lstat',racing):
            try:old_scan(root)
            except FileNotFoundError:checks.append('original_real_atomic_rename_failure_reproduced')
            else:raise AssertionError('Original race did not reproduce')
        final.rename(partial)
        with patch.object(Path,'lstat',racing):measured=scan.used_bytes(root)
        assert len(scan.RETRIES)==1 and measured==scan.once(root)
        assert measured>=final.lstat().st_blocks*512>=16384
        checks.append('new_full_scan_retry_counts_final_file_without_undercount')
        def unexpected(path,*args,**kwargs):
            if path==final:raise FileNotFoundError(2,'Synthetic unexpected deletion',str(final))
            return original(path,*args,**kwargs)
        with patch.object(Path,'lstat',unexpected):
            try:scan.used_bytes(root)
            except FileNotFoundError:checks.append('unexpected_nonpartial_deletion_not_ignored')
            else:raise AssertionError('Unexpected missing permanent file ignored')
    execution=json.loads((ROOT/'alignment/v94_parallel_predictive_evaluation/execution_plan.json').read_text())
    protocol=json.loads((ROOT/'alignment/v93_parallel_predictive_main/evaluation_protocol.json').read_text())
    training=json.loads((ROOT/'alignment/v93_parallel_predictive_main/completed.json').read_text())
    arm=next(r for r in training['results'] if r['arm']=='future')
    model=dict(arm='future',sha256=arm['checkpoints'][-1]['receipt']['sha256'])
    root=SHARED/'assets/cosmos_visual_alignment/v94_parallel_predictive_evaluation/rollouts/future/clean'
    rows=[]
    for case in protocol['cases'][:4]:
        destination=root/case['case_id'];metadata=json.loads((destination/'metadata.json').read_text())
        validate_result(destination,metadata,case,model,protocol)
        actions=np.load(destination/'actions.npy',allow_pickle=False)
        assert actions.shape==(metadata['steps'],7) and np.isfinite(actions).all()
        guard=json.loads((destination/'canonical_start_guard.json').read_text())
        assert guard['actual']==json.loads(Path(case['canonical_start_reference']).read_text())
        observer=json.loads((destination/'first_current_before_guard.json').read_text())
        assert all(observer['field_exact'].values())
        rows.append(dict(case_id=case['case_id'],destination=str(destination),
            outcome={k:metadata[k] for k in ['status','success','steps','termination_reason','exceptions']},
            already_enriched=metadata.get('v94_completed',False),metadata_sha256=sha(destination/'metadata.json'),
            immutable_artifact_sha256={name:sha(destination/name) for name in ['actions.npy','action_trace.jsonl','trial_contract.json','simulator_rollout.mp4']}))
    assert [r['already_enriched'] for r in rows]==[True,True,True,False]
    state=json.loads((ROOT/'alignment/v94_parallel_predictive_evaluation/budget.json').read_text());assert not state['active']
    assert execution['identity_sha256']==p['execution_plan_sha256']
    result=dict(status='completed_atomic_scan_reproduction_and_real_outcome_preservation_checks',CPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=p['identity_sha256'],checks=checks,reusable_future_results=rows,
        old_future_failed_job=7164501,old_future_completed_metadata=4,remaining_new_rollouts=16,
        no_stale_budget_leases=True,new_GPU_computation=0,new_policy_rollouts=0,new_training_updates=0)
    assert not (BASE/'CPU_verified.json').exists();write(BASE/'CPU_verified.json',result)
    print(result['status'],'reusable4_remaining16',flush=True)


if __name__=='__main__':main()
