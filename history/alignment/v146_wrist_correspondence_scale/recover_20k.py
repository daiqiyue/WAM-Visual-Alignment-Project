"""Restore the immutable 15k checkpoint to replay the lost 20k endpoint exactly."""

from argparse import ArgumentParser
import fcntl
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

from v33.common import allocation,digest,now,sha,write
from v92_checkpoint_io.checkpoint import decompress,load,stream_sha
from v110_key_selected_evaluation.dispatch_ood import observe,submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v173_full_motion_alignment.storage import capacity

from . import development, training as old
from .training import read


BASE=old.BASE/'recovery_20261120'
PLAN=BASE/'plan.json'
FAILED='7197621'
MID=15000


def source_receipt(path):
    import torch

    with path.open('rb') as f: raw=decompress(f)
    length=raw.getbuffer().nbytes; uncompressed=stream_sha(raw)
    x=torch.load(raw,map_location='cpu',weights_only=False)
    assert x['version']=='v84_head_fit_v1' and x['step']==MID and x['exact_training_resume_available'] and x['optimizer']['state']
    assert x['coverage']['split']=='train' and x['coverage']['unique_episodes']==308
    return dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path),format='gzip_of_original_torch_serialization',
                uncompressed_bytes=length,uncompressed_sha256=uncompressed,exact_training_resume_available=True,
                tensor_or_optimizer_precision_changed=False),x['plan_sha256']


def admit():
    old.assert_training_allowed()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    with (BASE/'submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not PLAN.exists() and not (BASE/'submission.json').exists()
        p=old.checked(); assert observe(FAILED)==('FAILED','1:0')
        original=old.OUT/f'GPU_{FAILED}';error=old.BASE/f'train-{FAILED}.log'
        prior_dispatch=development.OUT/'dispatch.json';d=read(prior_dispatch)
        assert observe(d['cpu_job'])==('COMPLETED','0:0') and d['status']=='training_terminal_requires_review' and not d['jobs']
        assert not development.PLAN.exists()
        failure=read(original/'capacity_20000.json');assert not failure['admitted'] and failure['projected_bytes']>failure['cap']
        assert 'AssertionError: 400022481152' in error.read_text()
        cp_dir=old.ASSETS/'training'/original.name; assert not (cp_dir/'step_20000.pt.gz').exists()
        cp,trained_plan=source_receipt(cp_dir/'step_15000.pt.gz');assert trained_plan==p['identity_sha256']
        trace=original/'updates.jsonl'; vals=[original/f'validation_{i}.json' for i in (MID,old.LAST)]
        lines=[json.loads(line) for line in trace.read_text().splitlines()]
        assert [r['index'] for r in lines]==list(range(old.FIRST,old.LAST))
        assert sum(v['used_pair'] for v in lines)==9744 and all(len(read(v)['rows'])==141 for v in vals)
        archive=BASE/'original_failed_eval_dispatch.json'; archive.write_bytes(prior_dispatch.read_bytes());assert sha(archive)==sha(prior_dispatch)
        inputs=(Path(__file__),old.PLAN,old.CORRESPONDENCES,trace,*vals,error,archive,
                old.BASE/'RECOVERY_GPU.sbatch',old.BASE/'RECOVERY_EVAL_CPU.sbatch')
        with storage_snapshot_lock():
            space=capacity();write(BASE/'capacity_at_recovery.json',space)
            if not space['admitted']:
                write(BASE/'admission.json',dict(status='capacity_unavailable',detail=space['projected_bytes']));return
            plan=dict(utc=now(),start=MID,end=old.LAST,original_plan=p['identity_sha256'],checkpoint=cp,
                      failed_job=FAILED,trace=str(trace),validation_mid=str(vals[0]),validation_final=str(vals[1]),
                      original_files_preserved=True,sources={str(f):sha(f) for f in inputs})
            plan['identity_sha256']=digest(plan);write(PLAN,plan)
            job=submit(['--time-min=03:00:00',str(old.BASE/'RECOVERY_GPU.sbatch')]); assert job
            write(BASE/'submission.json',dict(utc=now(),training_job=job,plan=plan['identity_sha256'],start=MID,end=old.LAST))
            evaluation=submit([f'--dependency=afterok:{job}',str(old.BASE/'RECOVERY_EVAL_CPU.sbatch')]); assert evaluation
            write(BASE/'eval_submission.json',dict(job=evaluation,training=job,dependency=f'afterok:{job}'))
            print(job,evaluation,flush=True)


def replay():
    import numpy as np
    import torch

    device=allocation(); old.assert_training_allowed()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    r=read(PLAN);p=old.checked()
    assert r['identity_sha256']==digest({k:v for k,v in r.items() if k!='identity_sha256'})
    assert r['original_plan']==p['identity_sha256'] and all(sha(f)==h for f,h in r['sources'].items())
    job=os.environ['SLURM_JOB_ID'];out=old.OUT/f'GPU_{job}';out.mkdir()
    policy=old.Runtime(out/'runtime','none',inference=True);opt=old.optimizer(policy)
    resumed=load(r['checkpoint'],policy,p,opt); assert resumed['step']==MID and policy.teacher is None
    data=old.Windows('train');data.coverage.update(resumed['coverage']['windows']);data.episodes_used.update(resumed['coverage']['episodes'])
    assert resumed['coverage']==data.coverage_report();del resumed
    valid=old.Windows('validation');corpus=read(old.CORRESPONDENCES);selected={'validation':corpus['validation_records']}
    original_mid=read(r['validation_mid']); states=old.state(policy,opt)
    assert old.validate(policy,valid,selected)==original_mid and old.same_values(states,old.state(policy,opt))
    del states
    mid=dict(step=MID,receipt=r['checkpoint'],fingerprint=old.fingerprint(policy.model),restored_exact=True,validation=r['validation_mid'],
             validation_sha256=sha(r['validation_mid']),metrics=original_mid['metrics'])
    keep={v['index']:v for v in corpus['records']}; trace=out/'updates.jsonl'
    with Path(r['trace']).open() as source, trace.open('x',buffering=1) as merged:
        for i,line in enumerate(source,old.FIRST):
            expected=json.loads(line); assert expected['index']==i
            if i<MID:
                merged.write(line);continue
            start=time.monotonic(); value=old.update(policy,data,i,keep.get(i),opt,p['weight'],probe=False)
            comparable={k:v for k,v in expected.items() if k!='elapsed'}
            assert value==comparable, (i,value,comparable)
            merged.write(json.dumps(dict(value,elapsed=time.monotonic()-start))+'\n')
            if (i+1)%100==0:print('EXACT_V146_REPLAY',i+1,flush=True)
    coverage=data.coverage_report();assert coverage['unique_episodes']==308
    end=old.validate(policy,valid,selected);assert end==read(r['validation_final'])
    with patch.object(old,'capacity',capacity):
        terminal=old.checkpoint(policy,opt,data,p,old.LAST,out,end)
    write(out/'completed.json',dict(utc=now(),job=job,node=device['NodeList'],status='complete_wrist_correspondence_20000',
          plan=p['identity_sha256'],new_steps=old.LAST-old.FIRST,coverage=coverage,milestones=[mid,terminal],
          update_log_sha256=sha(trace),clean_only=True,new_Plus_rollouts=0,
          recovery=dict(exact_replayed_updates=old.LAST-MID,failed_job=FAILED,original_trace_sha256=sha(r['trace']),
                        exact_endpoint_validation=True,original_checkpoint_unchanged=sha(mid['receipt']['path'])==mid['receipt']['sha256'])))


def evaluate():
    origin=development.TRAIN/'submission.json'
    r=read(BASE/'submission.json');assert observe(r['training_job'])==('COMPLETED','0:0')
    assert sha(BASE/'original_failed_eval_dispatch.json')==sha(development.OUT/'dispatch.json')

    def read_recovery(path):
        return read(BASE/'submission.json' if Path(path)==origin else path)

    with patch.multiple(development,read=read_recovery,capacity=capacity):
        development.dispatch()


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('mode',choices=('admit','replay','evaluate'));mode=cli.parse_args().mode
    {'admit':admit,'replay':replay,'evaluate':evaluate}[mode]()
