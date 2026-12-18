"""Recover one terminal zero-action reset failure using the frozen evaluation."""

import fcntl
import os
import shutil
import time
from unittest.mock import patch

from v33.common import now, sha
from v110_key_selected_evaluation.dispatch_ood import observe, submit

from . import development as evaluation


FAILED, PRIOR, GOOD = '7199457', '7196875', '7199456'
SOURCE_NODE = 'compute-node'
SUCCESSFUL_NODE = 'compute-node'
VERIFIED_NODES = ('compute-node', SUCCESSFUL_NODE)


def recover():
    output = evaluation.OUT
    path = output / 'dispatch.json'
    record_file = output / f'recovery_{FAILED}.json'
    with (output / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not record_file.exists()
        prior = evaluation.read(path)
        plan, protocol = evaluation.checked()
        assert observe(PRIOR) == ('COMPLETED', '0:0') and prior['CPU_job'] == PRIOR
        assert prior['terminal'] == dict(arm='aligned', shard=0, job=FAILED, state=['FAILED', '1:0'])
        assert prior['jobs'] == {'detached_0': GOOD, 'aligned_0': FAILED}
        assert observe(FAILED) == ('FAILED', '1:0') and observe(GOOD) == ('COMPLETED', '0:0')
        failure = output / 'aligned' / 'shard0' / f'GPU_{FAILED}'
        status = evaluation.read(failure / 'status.json')
        reset = evaluation.read(failure / 'reset' / 'progress.json')
        assert status['node'] == SOURCE_NODE and status['phase'] == 'reset'
        assert status['status'] == 'infrastructure_error' and status['no_outcome_imputed'] and not status['results']
        assert status['eval_plan_sha256'] == plan['identity_sha256'] and 'Canonical renderer reset mismatch' in status['error']
        assert reset['policy_actions'] == 0 and not reset['rows'][-1]['passed']
        assert not evaluation.proof('aligned', 0).exists()
        good = evaluation.read(output / 'detached' / 'shard0' / f'GPU_{GOOD}' / 'status.json')
        assert good['node'] == SUCCESSFUL_NODE and good['eval_plan_sha256'] == plan['identity_sha256']
        assert good['reset']['all_four_exact'] and len(evaluation.read(evaluation.proof('detached', 0))['rows']) == 20
        destination = evaluation.ASSETS / 'aligned' / 'evaluation' / 'rollouts' / 'clean'
        assert all(not (destination / case['case_id']).exists() for case in evaluation.reference.cases_for_shard(protocol, 0))
        original = output / f'dispatch_before_recovery_{FAILED}.json'
        assert not original.exists()
        shutil.copyfile(path, original)
        assert sha(path) == sha(original)
        replacement = None
        while replacement is None:
            replacement = submit(['--time-min=00:25:00', '--nodelist=' + SUCCESSFUL_NODE,
                                  str(evaluation.BASE / 'DEVELOPMENT_GPU.sbatch'), 'aligned', '0'])
            if replacement is None:
                time.sleep(30)
        record = dict(utc=now(), CPU_job=os.environ['SLURM_JOB_ID'], failed=FAILED, replacement=replacement,
                      source_node=SOURCE_NODE, target_node=SUCCESSFUL_NODE, policy_actions=0,
                      unchanged_eval_plan_sha256=plan['identity_sha256'], preserved_dispatch_sha256=sha(original),
                      failure_status_sha256=sha(failure / 'status.json'), reset_progress_sha256=sha(failure / 'reset' / 'progress.json'))
        evaluation.write(record_file, record)
        prior['jobs']['aligned_0'] = replacement
        prior['verified_renderer_recovery'] = record
        prior.pop('terminal')
        prior.update(utc=now(), status='same_protocol_replacement_submitted', CPU_job=record['CPU_job'])
        evaluation.write(path, prior)
    with patch.object(evaluation, 'NODES', VERIFIED_NODES):
        evaluation.dispatch()


if __name__ == '__main__':
    recover()
