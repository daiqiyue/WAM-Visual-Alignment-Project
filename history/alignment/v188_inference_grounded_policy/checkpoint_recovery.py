"""Retry only the 5k optimizer restore with its original gzip receipt."""

from argparse import ArgumentParser
import fcntl
import os
from unittest.mock import patch

from v33.common import now, sha, write
from v92_checkpoint_io import checkpoint
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock

from . import production as policy


FAILED = '7205696'
OLD_EVALUATOR = '7205628'
DEV = policy.BASE/'development'
RECOVERY = policy.OUT/'checkpoint_restore_recovery.json'


def gzip_receipt(record, optimizer):
    if 'format' in record:
        return record
    assert set(record)=={'arm','step','checkpoint','sha256','receipt'} and optimizer is not None
    assert record['arm']=='none' and record['step']==policy.START
    inner=record['receipt']
    assert inner['format']=='gzip_of_original_torch_serialization' and inner['exact_training_resume_available']
    assert (inner['path'],inner['sha256'])==(record['checkpoint'],record['sha256'])
    return inner


def test_receipts():
    inner=dict(path='/unchanged/checkpoint_5000.pt.gz',sha256='0'*64,format='gzip_of_original_torch_serialization',
               exact_training_resume_available=True)
    full=dict(arm='none',step=policy.START,checkpoint=inner['path'],sha256=inner['sha256'],receipt=inner)
    assert gzip_receipt(inner,None) is inner and gzip_receipt(full,object()) is inner
    for invalid,opt in ((full,None),(dict(full,sha256='1'*64),object()),(dict(full,step=policy.LAST),object())):
        try:
            gzip_receipt(invalid,opt)
        except AssertionError:
            pass
        else:
            raise AssertionError('An unqualified checkpoint envelope was accepted')
    return True


def execution_files():
    return (policy.BASE/'checkpoint_recovery.py',policy.BASE/'TRAIN_RECOVERY_GPU.sbatch')


def recover():
    policy.native.assert_training_allowed()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and test_receipts()
    with (policy.OUT/'dispatch.lock').open('a') as lock, (DEV/'dispatch.lock').open('a') as evaluator_lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(evaluator_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not RECOVERY.exists()
        plan=policy.checked()
        old=policy.OUT/'submission.json';old_data=policy.read(old)
        assert old_data['training_job']==FAILED and old_data['plan']==plan['identity_sha256']
        old_eval=DEV/'dispatch.json';state=policy.read(old_eval)
        assert state['cpu_job']==OLD_EVALUATOR and not state['jobs'] and state['training_terminal']==['FAILED','1:0']
        assert observe(FAILED)==('FAILED','1:0') and observe(OLD_EVALUATOR)==('COMPLETED','0:0')
        old_folder=policy.OUT/f'GPU_{FAILED}'
        log=policy.BASE/f'train-{FAILED}.log'
        assert "KeyError: 'format'" in log.read_text()
        assert not (old_folder/'updates.jsonl').exists() and not (old_folder/'completed.json').exists()
        assert not (policy.ASSETS/'training'/'checkpoint_10000.pt.gz').exists()
        evidence=old_folder/'validation_matched_native_10000.json';control=policy.read(evidence)
        assert len(control['action'])==142 and len(control['motion'])==233
        _,original=policy.native.pinned_model('none')
        nested=gzip_receipt(original,object())
        assert nested['sha256']==plan['base_sha']
        with storage_snapshot_lock():
            room=policy.capacity(plan['capacity_forecast'])
            write(policy.OUT/'capacity_before_restore_retry.json',room)
            if not room['admitted']:
                write(policy.OUT/'restore_retry_not_admitted.json',dict(utc=now(),projected_bytes=room['projected_bytes']))
                raise SystemExit(4)
            saved=policy.OUT/f'submission_original_{FAILED}.json'
            stopped=DEV/f'dispatch_original_{OLD_EVALUATOR}.json'
            for archive,original in ((saved,old),(stopped,old_eval)):
                if not archive.exists():archive.write_bytes(original.read_bytes())
                assert sha(archive)==sha(original)
            training=submit(['--dependency=afterok:'+os.environ['SLURM_JOB_ID'],'--kill-on-invalid-dep=yes',
                             str(policy.BASE/'TRAIN_RECOVERY_GPU.sbatch')]);assert training
            write(RECOVERY,dict(utc=now(),failed_job=FAILED,failed_dispatcher=OLD_EVALUATOR,replacement=training,
                 original_plan=plan['identity_sha256'],initial_checkpoint_sha256=nested['sha256'],optimizer_restore_preserved=True,
                 real_updates_in_failed_job=0,failed_trace_sha256=sha(log),failed_baseline_sha256=sha(evidence),
                 original_submission_sha256=sha(saved),original_dispatch_sha256=sha(stopped),
                 execution_sha256={str(f):sha(f) for f in execution_files()}))
            write(old,dict(utc=now(),training_job=training,plan=plan['identity_sha256'],recovery=sha(RECOVERY)))
            write(old_eval,dict(utc=now(),jobs={},status='awaiting_same_plan_restore_retry'))
    print(training,flush=True)


def train():
    p=policy.checked();proof=policy.read(RECOVERY)
    assert proof['replacement']==os.environ['SLURM_JOB_ID'] and proof['original_plan']==p['identity_sha256']
    assert proof['initial_checkpoint_sha256']==p['base_sha']
    assert all(sha(path)==h for path,h in proof['execution_sha256'].items())
    original=checkpoint.load

    def load(record,runtime,plan,opt=None):
        received=gzip_receipt(record,opt)
        if received is not record:
            assert received['sha256']==proof['initial_checkpoint_sha256']
            print('VERIFIED_5K_GZIP_RECEIPT_FOR_ORIGINAL_OPTIMIZER',flush=True)
        return original(received,runtime,plan,opt)

    with patch.object(checkpoint,'load',load):
        policy.train()


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('recover','train','test'))
    {'recover':recover,'train':train,'test':test_receipts}[parser.parse_args().mode]()
