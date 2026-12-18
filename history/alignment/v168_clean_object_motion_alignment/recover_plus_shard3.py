"""Resume the fixed Plus list after an initial zero-action camera mismatch."""

import fcntl
import os
from unittest.mock import patch

from v33.common import now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe, submit

from . import development as dev


FAILED='7206023'
CONTROLLER='7202269'
SHARD=3
NODE='compute-node'


def recover():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    dispatch=dev.OUT/'dispatch.json'
    archived=dev.OUT/f'dispatch_original_{FAILED}.json'
    recovery=dev.OUT/'recovery_plus_shard3.json'
    with (dev.OUT/'dispatch.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not recovery.exists()
        state=dev.read(dispatch);p,protocol=dev.reference.checked();plan=dev.read(dev.PLAN)
        assert state['cpu_job']==CONTROLLER and observe(CONTROLLER)==('COMPLETED','0:0')
        assert state['jobs'][str(SHARD)]==FAILED and state['eval_terminal']==['FAILED','1:0']
        path=dev.OUT/f'shard{SHARD}/GPU_{FAILED}/status.json';failed=dev.read(path)
        assert observe(FAILED)==('FAILED','1:0') and failed['status']=='infrastructure_error' and failed['phase']=='reset'
        assert 'Canonical renderer reset mismatch' in failed['error'] and not failed['results']
        assert failed['eval_plan_sha256']==plan['identity_sha256'] and p['case_ids']==plan['cases']
        assert not (dev.OUT/f'evaluation_claims/{dev.ARM}/shard{SHARD}').exists()
        assert not (dev.OUT/f'verified_shard{SHARD}.json').exists()
        orig=dev.prior.proof('matched_native',SHARD);control=dev.read(orig)
        assert str(control['job'])=='7196434' and observe('7196434')==('COMPLETED','0:0')
        fixed=dev.reference.cases_for_shard(protocol,SHARD)
        assert [x['case_id'] for x in fixed]==[r['case_id'] for r in control['rows']]
        for case in fixed:
            assert case['suite']=='plus'
            assert not (dev.ASSETS/'evaluation'/'rollouts'/'plus'/case['case_id']).exists()
        for earlier in range(SHARD):
            accepted=dev.read(dev.OUT/f'verified_shard{earlier}.json')
            assert len(accepted['rows'])==20 and accepted['eval_plan_sha256']==plan['identity_sha256']
            assert observe(str(accepted['job']))==('COMPLETED','0:0')
        if not archived.exists():archived.write_bytes(dispatch.read_bytes())
        assert sha(archived)==sha(dispatch)
        new=submit(['--time-min=00:35:00','--nodelist='+NODE,str(dev.BASE/'DEVELOPMENT_GPU.sbatch'),str(SHARD)])
        assert new
        state['jobs'][str(SHARD)]=new;state.pop('eval_terminal')
        state.update(status='resuming_zero_action_failure',utc=now(),cpu_job=os.environ['SLURM_JOB_ID'])
        write(dispatch,state)
        write(recovery,dict(utc=now(),failed=FAILED,replacement=new,node=NODE,scientific_plan_sha256=sha(dev.PLAN),
              original_failure_sha256=sha(path),source_node_matched_case_sha256=sha(orig),
              old_dispatch_sha256=sha(archived),failed_policy_actions=0,preserved_other_shards=[0,1,2]))
    print(new,flush=True)

    def on_qualified_node(args):
        return submit([('--nodelist='+NODE) if arg.startswith('--nodelist=') else arg for arg in args])

    with patch.object(dev.runner,'submit',on_qualified_node):
        dev.execute(None)


if __name__=='__main__':recover()
