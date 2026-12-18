"""Resume the immutable v123 evaluator with named CLI arguments."""

import fcntl
import os

from v33.common import now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v121_adapter_interpolation import evaluation as reference

from . import development


ORIGINAL_CONTROLLER = '7190925'
EXPECTED_FAILURES = {'norm_only': '7193098', 'action_protected': '7193099'}


def named(arguments):
    arm, shard = arguments[-2:]
    assert arm in EXPECTED_FAILURES and shard in set(map(str,range(7)))
    assert arguments[-3] == str(development.BASE/'DEVELOPMENT_GPU.sbatch')
    return [*arguments[:-2],'--arm',arm,'--shard',shard]


def recover():
    p, protocol = development.checked()
    assert observe(ORIGINAL_CONTROLLER)[0] not in reference.LIVE
    with (development.EVAL/'dispatch.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = development.EVAL/'dispatch.json'
        state = development.read(path)
        if 'archived_zero_action_cli_attempts' not in state:
            assert {r['arm']:r['job'] for r in state['jobs']} == EXPECTED_FAILURES
            proofs = []
            for r in state['jobs']:
                arm, shard, job = (r[k] for k in ('arm','shard','job'))
                assert shard == 0 and observe(job)==('FAILED','2:0')
                log = development.BASE/f'evaluation-{job}.log'
                assert f'unrecognized arguments: {arm} {shard}' in log.read_text()
                assert not development.location(arm,shard,job).exists()
                assert not any(development.trial_dir(arm,c).exists() for c in reference.cases_for_shard(protocol,shard))
                proofs.append(dict(r, zero_scored_or_executed_actions=True, stderr_sha256=sha(log), source=str(log)))
            snapshot = development.EVAL/'dispatch_before_cli_recovery.json'
            assert not snapshot.exists()
            write(snapshot,state)
            repaired = dict(state, jobs=[], archived_zero_action_cli_attempts=proofs, utc=now(),
                            previous_controller=ORIGINAL_CONTROLLER, CPU_job=os.environ['SLURM_JOB_ID'],
                            original_eval_plan_sha256=p['identity_sha256'], status='resuming_same_evaluation_with_named_arguments')
            write(path,repaired)
    original = development.submit
    development.submit = lambda arguments: original(named(arguments))
    development.dispatch()


if __name__=='__main__':
    recover()
