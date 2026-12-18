"""Move only the failed zero-action allocation to the qualified renderer node."""

import fcntl
import os
from unittest.mock import patch

from v33.common import now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe

from . import development as previous


FAILED, ORIGINAL_CONTROLLER, PRIMARY = '7194984', '7192712', 'compute-node'
NATIVE = '7194983'
ARM, KEY = 'correspondence', 'correspondence_0'


def failure():
    directory = previous.location(ARM, 0, FAILED)
    status_path, reset_path = directory/'status.json', directory/'reset/progress.json'
    s, r = previous.read(status_path), previous.read(reset_path)
    assert observe(FAILED) == ('FAILED', '1:0')
    assert s['status'] == 'infrastructure_error' and s['no_outcome_imputed'] and s['results'] == []
    assert s['node'] == 'compute-node' and 'Canonical renderer reset mismatch' in s['error']
    assert r['policy_actions'] == 0 and len(r['rows']) == 1 and r['rows'][0]['case_id'] == 'clean_t00_i07'
    assert r['rows'][0]['fields_exact'] == dict(image_sha256=False, wrist_sha256=False, proprio_sha256=True,
               instruction=True, post_warmup_simulator_state_sha256=True)
    assert not (directory/'runtime').exists() and not previous.proof(ARM,0).exists()
    assert not list((previous.ASSETS/ARM/'evaluation/rollouts').glob('*/*'))
    return s, status_path, reset_path


def run():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert observe(ORIGINAL_CONTROLLER) == ('COMPLETED', '0:0')
    plan, protocol = previous.checked()
    s, status_path, reset_path = failure()
    assert s['eval_plan_sha256'] == plan['identity_sha256']
    native_path = previous.location('matched_native', 0, NATIVE)/'status.json'
    native = previous.read(native_path)
    assert native['eval_plan_sha256'] == plan['identity_sha256'] and native['node'] == PRIMARY
    assert native['reset']['all_four_exact'] and native['IPC']['bitwise_equal_physical_actions']
    assert observe(NATIVE)[0] in ('RUNNING','COMPLETING','COMPLETED')
    dispatch = previous.OUT/'dispatch.json'
    handoff = previous.OUT/'reset_recovery_7194984.json'
    with (previous.OUT/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = previous.read(dispatch)
        assert state['CPU_job'] == ORIGINAL_CONTROLLER and state['status'] == 'terminal_shard_requires_review'
        assert state['terminal'] == dict(key=KEY, job=FAILED, state=['FAILED','1:0'])
        assert state['jobs'] == {KEY:FAILED, 'matched_native_0':NATIVE}
        assert not handoff.exists()
        archive = previous.OUT/'dispatch_before_reset_recovery_7194984.json'
        assert not archive.exists()
        write(archive,state)
        write(handoff,dict(utc=now(), recovery_CPU=os.environ['SLURM_JOB_ID'], primary=PRIMARY,
             failed_job=FAILED, matched_native_unchanged=NATIVE, zero_policy_actions=True, failed_status_sha256=sha(status_path),
             reset_failure_sha256=sha(reset_path), native_pass_paths=str(native_path), native_pass_sha256_at_observation=sha(native_path),
             original_dispatch_sha256=sha(archive), eval_plan_sha256=plan['identity_sha256'], same_cases=len(protocol['cases']),
             same_checkpoint=True, same_code=True, new_storage_allowance=0))
        state['jobs'].pop(KEY)
        state['reset_recovery'] = str(handoff)
        state.pop('terminal')
        write(dispatch,state)
    with patch.object(previous, 'NODES', (PRIMARY,PRIMARY)):
        previous.dispatch()


if __name__ == '__main__':
    run()
