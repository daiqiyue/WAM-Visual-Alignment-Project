"""Preserve a zero-action reset mismatch and continue fixed v126 scoring."""

import fcntl
import os

from v33.common import now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v121_adapter_interpolation import evaluation as reference

from . import development as d


OLD_CONTROLLER='7193222'
FAILED='7193553'
VALIDATED_NODE='compute-node'
ARM='consistency'


def run():
    assert observe(OLD_CONTROLLER)==('COMPLETED','0:0') and observe(FAILED)==('FAILED','1:0')
    p,protocol=d.checked()
    status=d.location(ARM,0,FAILED)/'status.json';s=d.read(status)
    reset_file=status.parent/'reset/progress.json';reset=d.read(reset_file)
    mismatch=reset['rows'][-1]
    assert s['eval_plan_sha256']==p['identity_sha256'] and s['phase']=='renderer'
    assert s['no_outcome_imputed'] and not s['results'] and reset['policy_actions']==0
    assert 'Canonical renderer reset mismatch' in s['error'] and not mismatch['passed']
    assert mismatch['fields_exact']['post_warmup_simulator_state_sha256'] and mismatch['fields_exact']['proprio_sha256']
    assert not mismatch['fields_exact']['image_sha256'] and not mismatch['fields_exact']['wrist_sha256']
    assert not any((d.ASSETS/ARM/'evaluation'/'rollouts'/case['suite']/case['case_id']).exists()
                   for case in reference.cases_for_shard(protocol,0))
    path=d.ROOT_OUT/'dispatch.json'
    archival=d.ROOT_OUT/f'dispatch_before_renderer_recovery_{FAILED}.json'
    with (d.ROOT_OUT/'dispatch.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=d.read(path)
        if not archival.exists():
            assert state['jobs']['consistency_0']==FAILED and state['jobs']['matched_fm_0']=='7193552'
            write(archival,state)
            state['jobs'].pop('consistency_0')
            state.update(utc=now(),status='retrying_same_zero_action_case_on_verified_renderer',CPU_job=os.environ['SLURM_JOB_ID'],
                         archived_renderer_failure=dict(job=FAILED,no_actions=True,status_sha256=sha(status),
                                                        reset_sha256=sha(reset_file),node=s['node'],
                                                        retry_node=VALIDATED_NODE,eval_plan_sha256=p['identity_sha256']))
            write(path,state)
    d.NODES=(VALIDATED_NODE,VALIDATED_NODE)
    d.dispatch()


if __name__=='__main__':
    run()
