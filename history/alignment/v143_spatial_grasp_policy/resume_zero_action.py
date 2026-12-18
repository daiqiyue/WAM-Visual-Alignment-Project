"""Resume fixed evaluation from a terminal, demonstrably zero-action reset failure."""

import fcntl
import os
import shutil
import time
from unittest.mock import patch

from v33.common import now, sha
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from . import development as evaluation


RENDERER_NODES = ('compute-node', 'compute-node')


def replace():
    output = evaluation.OUT
    dispatch = output / 'dispatch.json'
    with (output / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        current = evaluation.read(dispatch)
        if current['status'] != 'shard_terminal_requires_review':
            return False
        terminal = current['terminal']
        arm, shard, failed = (terminal[k] for k in ('arm', 'shard', 'job'))
        assert current['jobs'][f'{arm}_{shard}'] == failed
        assert observe(failed) == ('FAILED', '1:0')
        dirpath = output / arm / f'shard{shard}' / f'GPU_{failed}'
        status_path, reset_path = dirpath / 'status.json', dirpath / 'reset' / 'progress.json'
        status, guard = evaluation.read(status_path), evaluation.read(reset_path)
        manifest, protocol = evaluation.checked()
        assert status['eval_plan_sha256'] == manifest['identity_sha256']
        assert status['status'] == 'infrastructure_error' and status['phase'] == 'reset'
        assert not status['results'] and status['no_outcome_imputed'] and 'Canonical renderer reset mismatch' in status['error']
        assert guard['policy_actions'] == 0 and not guard['rows'][-1]['passed']
        assert not evaluation.proof(arm, shard).exists()
        cases = evaluation.reference.cases_for_shard(protocol, shard)
        folder = evaluation.ASSETS / arm / 'evaluation' / 'rollouts'
        assert all(not (folder / item['suite'] / item['case_id']).exists() for item in cases)
        history = current.setdefault('zero_action_recovery_history', [])
        if sum(r['arm'] == arm and r['shard'] == shard for r in history) >= 2:
            return False
        target = next((n for n in RENDERER_NODES if n != status['node']), RENDERER_NODES[0])
        backup = output / f'dispatch_before_recovery_{failed}.json'
        assert not backup.exists()
        shutil.copyfile(dispatch, backup)
        replacement = None
        while replacement is None:
            replacement = submit(['--time-min=00:25:00', '--nodelist=' + target,
                                  str(evaluation.BASE / 'DEVELOPMENT_GPU.sbatch'), arm, str(shard)])
            if replacement is None:
                time.sleep(30)
        note = dict(utc=now(), arm=arm, shard=shard, failed=failed, replacement=replacement, policy_actions=0,
                    failed_node=status['node'], requested_node=target, unchanged_plan=manifest['identity_sha256'],
                    status_sha256=sha(status_path), reset_sha256=sha(reset_path), prior_dispatch_sha256=sha(backup))
        history.append(note)
        current['jobs'][f'{arm}_{shard}'] = replacement
        current.pop('terminal')
        current.update(utc=now(), status='same_protocol_replacement_submitted', CPU_job=os.environ['SLURM_JOB_ID'])
        evaluation.write(output / f'recovery_{failed}.json', note)
        evaluation.write(dispatch, current)
        return True


def run():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    first = evaluation.read(evaluation.OUT / 'dispatch.json')
    assert observe(first['CPU_job']) == ('COMPLETED', '0:0')
    while replace():
        with patch.object(evaluation, 'NODES', RENDERER_NODES):
            evaluation.dispatch()


if __name__ == '__main__':
    run()
