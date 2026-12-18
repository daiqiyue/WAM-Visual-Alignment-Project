"""Recover the detached clean shard only after a zero-action renderer reset failure."""
import fcntl
import os
from pathlib import Path
from unittest.mock import patch

from v33.common import ROOT,now,sha,write
from v110_key_selected_evaluation.dispatch_ood import observe,submit

from . import development as dev


FAILED='7203835'
ORIGINAL_CONTROLLER='7200534'
ALIGNED='7203836'
GOOD_NODES=('compute-node','compute-node')


def recover():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    begin=dev.OUT/'dispatch.json'; archive=dev.OUT/'dispatch_failed_before_actions_7203835.json'
    provenance=dev.OUT/'recovery_first_clean.json'
    with (dev.OUT/'dispatch.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not archive.exists() and not provenance.exists()
        failed=dev.OUT/'detached'/'shard0'/f'GPU_{FAILED}'/'status.json'; proof=dev.read(failed)
        old=dev.read(begin); plan,_=dev.checked()
        assert old['jobs']=={'detached_0':FAILED,'aligned_0':ALIGNED} and old['terminal']['job']==FAILED
        assert old['CPU_job']==ORIGINAL_CONTROLLER and observe(ORIGINAL_CONTROLLER)==('COMPLETED','0:0')
        assert observe(FAILED)==('FAILED','1:0') and proof['status']=='infrastructure_error'
        assert not proof['results'] and proof['phase']=='reset' and proof['eval_plan_sha256']==plan['identity_sha256']
        assert 'Canonical renderer reset mismatch' in proof['error']
        assert not (dev.OUT/'detached/evaluation_claims/detached/shard0').exists()
        assert not (dev.ASSETS/'detached/evaluation/rollouts/clean').exists()
        assert not dev.proof('detached',0).exists()
        reference=ROOT/'alignment/v119_wrist_change/paired_eval/20000/change_weighted_wrist/verified_shard0.json'
        rows=dev.read(reference)['rows']; assert len(rows)==20
        assert {str(r['GPU_job']) for r in rows}=={'7199416'} and {r['protocol_sha256'] for r in rows}=={plan['protocol']}
        assert observe('7199416')==('COMPLETED','0:0')
        archive.write_bytes(begin.read_bytes());assert sha(archive)==sha(begin)
        job=submit(['--time-min=00:25:00','--nodelist='+GOOD_NODES[0],str(dev.BASE/'DEVELOPMENT_GPU.sbatch'),'detached','0']);assert job
        old['jobs']['detached_0']=job;old.pop('terminal')
        old.update(utc=now(),status='resuming_original_zero_action_failure',CPU_job=os.environ['SLURM_JOB_ID'])
        write(begin,old)
        write(provenance,dict(utc=now(),failed=FAILED,replacement=job,preserved_aligned=ALIGNED,failed_claim_released=True,
              proof_sha256=sha(failed),archived_dispatch_sha256=sha(archive),original_plan_sha256=sha(dev.PLAN),
              raw_reference_clean_sha256=sha(reference),new_required_node=GOOD_NODES[0],zero_elapsed_policy_steps_in_failed=True,
              same_checkpoints_protocol_and_cases=True,recovery_job=os.environ['SLURM_JOB_ID']))
        print(job,flush=True)
    with patch.object(dev,'NODES',GOOD_NODES):
        dev.run(None,None)


if __name__=='__main__':recover()
