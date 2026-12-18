"""Resume the fixed paired evaluation after a failed reset before any trial."""

import fcntl
import os
from unittest.mock import patch

from v33.common import now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe, submit

from . import development as dev


FAILED = '7204896'
PREVIOUS_CONTROLLER = '7204124'
HEALTHY = '7204895'
NODE = 'compute-node'


def recover():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    location = dev.OUT / 'dispatch.json'
    saved = dev.OUT / f'dispatch_failed_before_actions_{FAILED}.json'
    provenance = dev.OUT / 'recovery_plus_shard3.json'
    with (dev.OUT / 'dispatch.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not provenance.exists()
        state = dev.read(location)
        plan, protocol = dev.checked()
        assert state['CPU_job'] == PREVIOUS_CONTROLLER and observe(PREVIOUS_CONTROLLER) == ('COMPLETED', '0:0')
        assert state['terminal'] == dict(arm='aligned', shard=3, job=FAILED, state=['FAILED', '1:0'])
        assert state['jobs']['detached_3'] == HEALTHY and state['jobs']['aligned_3'] == FAILED
        assert observe(HEALTHY)[0] in dev.reference.LIVE or observe(HEALTHY) == ('COMPLETED', '0:0')
        failure = dev.OUT / 'aligned' / 'shard3' / f'GPU_{FAILED}' / 'status.json'
        old = dev.read(failure)
        assert observe(FAILED) == ('FAILED', '1:0') and old['status'] == 'infrastructure_error'
        assert not old['results'] and old['phase'] == 'reset' and old['eval_plan_sha256'] == plan['identity_sha256']
        assert 'Canonical renderer reset mismatch' in old['error']
        assert not (dev.OUT / 'aligned/evaluation_claims/aligned/shard3').exists()
        assert not dev.proof('aligned', 3).exists()
        planned = [r['case_id'] for r in protocol['cases'] if r['suite']=='plus'][40:60]
        assert len(planned) == 20
        assert not any((dev.ASSETS/'aligned/evaluation/rollouts/plus'/case).exists() for case in planned)
        last_good = dev.proof('detached', 2)
        verified = dev.read(last_good)
        assert verified['job'] == '7204612' and verified['eval_plan_sha256'] == plan['identity_sha256']
        assert observe(str(verified['job'])) == ('COMPLETED', '0:0')
        if not saved.exists():
            saved.write_bytes(location.read_bytes())
        assert sha(saved) == sha(location)
        job = submit(['--time-min=00:25:00','--nodelist='+NODE,str(dev.BASE/'DEVELOPMENT_GPU.sbatch'),'aligned','3'])
        assert job
        state['jobs']['aligned_3'] = job
        state.pop('terminal')
        state.update(status='resuming_original_zero_action_failure', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'])
        write(location, state)
        write(provenance, dict(utc=now(), failed=FAILED, replacement=job, healthy=HEALTHY, node=NODE,
              original_cases=planned, scored_actions_in_failure=0, retained_archive_sha256=sha(saved),
              exact_plan_sha256=sha(dev.PLAN), original_failure_sha256=sha(failure), node_evidence_sha256=sha(last_good)))
        print(job, flush=True)
    with patch.object(dev, 'NODES', (NODE, NODE)):
        dev.run(None, None)


if __name__ == '__main__':
    recover()
