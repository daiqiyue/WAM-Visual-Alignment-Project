"""Use actual historical success and520-step failure; never count them as v94."""
import json
import os
from pathlib import Path
import shutil
import tempfile
from .audit import check_trial,paired,read
from .clean import AUDIT,audit_plan
from v33.common import ROOT,SHARED,sha,write


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    p=audit_plan();old=read(ROOT/'alignment/v80_native7500_evaluation/evaluation_plan.json')
    root=SHARED/'assets/cosmos_visual_alignment/v80_native7500_evaluation/rollouts/none'
    fixtures=p['historical_fixture_cases'];rows=[]
    for cid in fixtures:
        case=next(c for c in old['cases'] if c['case_id']==cid)
        model=dict(arm='none',sha256=old['models']['none']['sha256'])
        dest=root/case['suite']/cid
        rows.append(check_trial(dest,case,model,old['identity_sha256'],False))
    assert sorted(r['success'] for r in rows)==[0,1]
    assert next(r for r in rows if not r['success'])['termination_reason']=='520_step_limit'
    case=next(c for c in old['cases'] if c['case_id']==fixtures[0]);dest=root/case['suite']/case['case_id']
    checks=['actual_historical_success_validated','actual_historical_520step_failure_retained']
    with tempfile.TemporaryDirectory(prefix='v94_result_audit_') as t:
        target=Path(t)
        for item in dest.iterdir():
            if item.is_file():(target/item.name).symlink_to(item)
        metadata=read(dest/'metadata.json');(target/'metadata.json').unlink()
        metadata['checkpoint_sha256']='0'*64;(target/'metadata.json').write_text(json.dumps(metadata))
        try:check_trial(target,case,model,old['identity_sha256'],False)
        except AssertionError:checks.append('wrong_checkpoint_metadata_rejected')
        else:raise AssertionError('Wrong checkpoint accepted')
        try:check_trial(dest,case,model,'0'*64,False)
        except AssertionError:checks.append('wrong_protocol_rejected')
        else:raise AssertionError('Wrong protocol accepted')
        try:check_trial(dest,case,model,old['identity_sha256'],True)
        except (AssertionError,KeyError,FileNotFoundError):checks.append('old_result_cannot_pass_as_new_v94')
        else:raise AssertionError('Historical result passed as v94')
    # Real outcome pairs copied only as a mathematical fixture, never a result.
    control=[dict(r,arm='control') for r in rows]
    inverse=[dict(r,arm='inverted',success=1-r['success']) for r in rows]
    contrast=paired(control+inverse,'control','inverted')
    assert len(contrast['wins'])==len(contrast['losses'])==1 and contrast['net_percentage_points']==0
    checks.append('discordant_success_and_failure_pairing_both_retained')
    out=dict(status='completed_actual_fixture_and_rejection_tests',CPU_job=os.environ.get('SLURM_JOB_ID'),
        plan_sha256=p['identity_sha256'],checks=checks,fixtures=[dict(case=r['case_id'],metadata=r['metadata'],sha256=r['metadata_sha256']) for r in rows],
        new_policy_rollouts=0,new_training_updates=0,scope='Historical files read-only; synthetic corruption only inside own temporary directory. Does not validate unrun new policies.')
    assert not (AUDIT/'CPU_verified.json').exists();write(AUDIT/'CPU_verified.json',out);print(json.dumps(out),flush=True)


if __name__=='__main__':main()
