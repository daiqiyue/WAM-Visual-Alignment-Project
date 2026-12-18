"""Resume the fixed Plus cases after an initial camera reset rejected all actions."""

import fcntl
import os
import subprocess
from unittest.mock import patch

from v33.common import now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v133_new_visual_motion import development as runner
from v121_adapter_interpolation import evaluation as reference

from . import development as dev


FAILED='7208138'
CONTROLLER='7204283'
SHARD=5
NODE='compute-node'


def recover():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    dispatch=dev.OUT/'dispatch.json'
    archive=dev.OUT/f'dispatch_original_{FAILED}.json'
    outcome=dev.OUT/f'recovery_{FAILED}.json'
    with (dev.OUT/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not outcome.exists()
        state=runner.read(dispatch); plan=runner.read(dev.PLAN); _,protocol=reference.checked()
        assert plan['protocol']==protocol['identity_sha256']
        assert all(sha(k)==h for k,h in plan['sources'].items())
        assert state['cpu_job']==CONTROLLER and observe(CONTROLLER)==('COMPLETED','0:0')
        assert state['jobs'][str(SHARD)]==FAILED and state['eval_terminal']==['FAILED','1:0']
        assert observe(FAILED)==('FAILED','1:0')
        failure=dev.OUT/f'shard{SHARD}/GPU_{FAILED}/status.json'; status=runner.read(failure)
        assert status['status']=='infrastructure_error' and status['phase']=='reset' and not status['results']
        assert 'Canonical renderer reset mismatch' in status['error'] and status['eval_plan_sha256']==plan['identity_sha256']
        assert not (dev.OUT/f'evaluation_claims/{dev.ARM}/shard{SHARD}').exists()
        assert not (dev.OUT/f'verified_shard{SHARD}.json').exists()
        prior=dev.BASE.parent/'v168_clean_object_motion_alignment/development/verified_shard5.json'
        known=runner.read(prior); job=str(known['job'])
        terminal=subprocess.check_output(['sacct','-X','-j',job,'-n','-P','-o','JobID,State,ExitCode,NodeList'],text=True).strip()
        assert terminal==f'{job}|COMPLETED|0:0|{NODE}'
        cases=reference.cases_for_shard(protocol,SHARD)
        assert [r['case_id'] for r in cases]==[r['case_id'] for r in known['rows']]
        assert all(r['suite']=='plus' and not (dev.ASSETS/'evaluation'/'rollouts'/'plus'/r['case_id']).exists() for r in cases)
        for earlier in range(SHARD):
            proof=runner.read(dev.OUT/f'verified_shard{earlier}.json')
            assert proof['eval_plan_sha256']==plan['identity_sha256'] and len(proof['rows'])==20
            assert observe(str(proof['job']))==('COMPLETED','0:0')
        if not archive.exists():
            archive.write_bytes(dispatch.read_bytes())
        assert sha(dispatch)==sha(archive)
        replacement=submit(['--time-min=00:35:00','--nodelist='+NODE,str(dev.BASE/'DEVELOPMENT_GPU.sbatch'),str(SHARD)])
        assert replacement
        state['jobs'][str(SHARD)]=replacement
        state.pop('eval_terminal')
        state.update(status='resuming_zero_action_render_error',utc=now(),cpu_job=os.environ['SLURM_JOB_ID'])
        write(dispatch,state)
        write(outcome,dict(utc=now(),failed=FAILED,replacement=replacement,node=NODE,failed_policy_actions=0,
                          plan_sha256=sha(dev.PLAN),failure_sha256=sha(failure),archive_sha256=sha(archive),
                          same_case_known_good_sha256=sha(prior),preserved_proofs=list(range(SHARD))))
    print(replacement,flush=True)

    def on_qualified_node(args):
        return submit([('--nodelist='+NODE) if arg.startswith('--nodelist=') else arg for arg in args])

    with patch.object(runner,'submit',on_qualified_node):
        dev.execute(None)


if __name__=='__main__':
    recover()
