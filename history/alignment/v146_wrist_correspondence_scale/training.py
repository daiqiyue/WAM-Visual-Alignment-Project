"""Continue the audited v129 model, optimizer and action correspondence loss."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v34.verify_training import same_values
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load, save
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v98_native_relation_qualification.qualify import state
from v98_native_relation_qualification.runtime import Runtime, optimizer
from v107_action_key_main.common import assert_training_allowed
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v121_adapter_interpolation import evaluation as reference
from v129_motion_correspondence.qualify import update, validate
from v129_motion_correspondence.train import checked as original_plan

from .prepare import BASE, FIRST, LAST, PLAN as CORRESPONDENCES
from .storage import ASSETS, TRAIN_BYTES, capacity


OUT=BASE/'training'
PLAN=OUT/'plan.json'
SOURCE=ROOT/'alignment/v129_motion_correspondence/production/GPU_7192668/completed.json'
POINTS=(15000, LAST)


def freeze():
    assert not PLAN.exists()
    report=read(CORRESPONDENCES)
    assert report['identity_sha256']==digest({k:v for k,v in report.items() if k!='identity_sha256'})
    assert report['only_original_clean_training'] and report['prior_validation_pairs_exact']
    assert observe(report['job'])==('COMPLETED','0:0') and all(sha(k)==v for k,v in report['sources'].items())
    original=original_plan()
    starting=read(SOURCE)
    assert starting['plan_sha256']==original['identity_sha256'] and starting['exact_parameters_optimizer_rng_and_actions']
    assert starting['steps']==5000 and starting['checkpoint']['sha256']==report['initial_checkpoint']
    assert observe(starting['job'])==('COMPLETED','0:0') and starting['no_Plus_frames']
    assert sha(starting['checkpoint']['path'])==starting['checkpoint']['sha256']
    manifest,protocol=reference.checked()
    assert original['case_ids']==manifest['case_ids'] and original['protocol_sha256']==protocol['identity_sha256']
    with storage_snapshot_lock():
        estimate=capacity()
        write(OUT/'capacity.json',estimate)
        if not estimate['admitted']:
            write(OUT/'admission_status.json',dict(utc=now(),status='waiting_for_shared_capacity',bytes=estimate['projected_bytes']))
            return False
        sources=(Path(__file__),BASE/'storage.py',BASE/'TRAIN_GPU.sbatch',SOURCE,CORRESPONDENCES,reference.MANIFEST,
                 SOURCE.parents[1]/'plan.json',ROOT/'alignment/v129_motion_correspondence/qualify.py',
                 ROOT/'alignment/v6/data.py',ROOT/'alignment/v143_spatial_grasp_policy/GPU_ENV.sh')
        p=dict(utc=now(), start=FIRST,end=LAST,points=list(POINTS),weight=original['weight'],native_sha256=original['model'],
               initial=starting['checkpoint'],start_fingerprint=starting['native_runtime_fingerprint'],
               clean_train_only=True,cases=manifest['case_ids'],protocol=protocol['identity_sha256'],
               sources={str(s):sha(s) for s in sources},capacity_sha256=sha(OUT/'capacity.json'))
        p['identity_sha256']=digest(p)
        write(PLAN,p)
    return True


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(k)==v for k,v in p['sources'].items())
    assert p['start']==FIRST and p['end']==LAST and p['clean_train_only']
    assert sha(OUT/'capacity.json')==p['capacity_sha256'] and read(OUT/'capacity.json')['admitted']
    return p


def checkpoint(rt,opt,data,p,step,where,metrics):
    val_path=where/f'validation_{step}.json'
    write(val_path,metrics)
    with storage_snapshot_lock():
        space=capacity()
        write(where/f'capacity_{step}.json',space)
        assert space['admitted'],space['projected_bytes']
        folder=ASSETS/'training'/where.name
        receipt=save(folder/f'step_{step}.pt.gz',rt,opt,step,data.coverage_report(),p,include_optimizer=True)
        assert used_bytes(ASSETS/'training')<=TRAIN_BYTES
    saved=state(rt,opt)
    obs=Windows('validation').get(0)['current']
    action=rt.predict_action(obs,7)
    with torch.no_grad():
        next(q for q in rt.model.parameters() if q.requires_grad).add_(.01)
        next(iter(opt.state.values()))['exp_avg'].add_(.01)
        torch.rand(3,device='cuda')
    data=load(receipt,rt,p,opt)
    assert data['step']==step and same_values(saved,state(rt,opt)) and np.array_equal(action,rt.predict_action(obs,7))
    return dict(step=step,receipt=receipt,fingerprint=fingerprint(rt.model),restored_exact=True,
                validation=str(val_path),validation_sha256=sha(val_path),metrics=metrics['metrics'])


def train():
    device=allocation()
    assert_training_allowed()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p=checked(); original=original_plan(); corpus=read(CORRESPONDENCES)
    assert p['weight']==original['weight'] and p['initial']['sha256']==corpus['initial_checkpoint']
    job=os.environ['SLURM_JOB_ID']; out=OUT/f'GPU_{job}';out.mkdir()
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    rt=Runtime(out/'runtime','none',inference=True)
    opt=optimizer(rt)
    restored=load(p['initial'],rt,original,opt)
    assert restored['step']==FIRST and restored['coverage']['split']=='train'
    assert fingerprint(rt.model)==p['start_fingerprint'] and rt.teacher is None
    del restored
    data,val=Windows('train'),Windows('validation')
    kept={r['index']:r for r in corpus['records']}
    probe_index=min(kept)
    selected={'validation':corpus['validation_records']}
    initial=validate(rt,val,selected)
    parent=read(SOURCE)['validation'][str(FIRST)]
    assert sha(parent['file'])==parent['sha256'] and initial==read(parent['file'])
    write(out/'initial_restore.json',dict(step=FIRST, source_sha256=p['initial']['sha256'],
          exact_historical_validation=True,original_adam_optimizer_RNG_loaded=True,metrics=initial['metrics']))
    milestones=[]
    with (out/'updates.jsonl').open('x',buffering=1) as f:
        for i in range(FIRST,LAST):
            start=time.monotonic()
            row=update(rt,data,i,kept.get(i),opt,p['weight'],probe=i==probe_index)
            f.write(json.dumps(dict(row,elapsed=time.monotonic()-start))+'\n')
            position=i+1
            if position==FIRST+1 or position%100==0:
                write(out/'progress.json',dict(job=job,utc=now(),step=position,retained_additional_updates=position-FIRST))
                print('CONTINUED_WRIST_CORRESPONDENCE',position,row['action_FM'],row['contrast'],flush=True)
            if position in POINTS:
                validation=validate(rt,val,selected)
                assert len(validation['rows'])==141
                milestones.append(checkpoint(rt,opt,data,p,position,out,validation))
    coverage=data.coverage_report()
    assert coverage['unique_episodes']==308 and rt.teacher is None
    write(out/'completed.json',dict(utc=now(),job=job,node=device['NodeList'],status='complete_wrist_correspondence_20000',
          plan=p['identity_sha256'],new_steps=LAST-FIRST,coverage=coverage,milestones=milestones,
          update_log_sha256=sha(out/'updates.jsonl'),clean_only=True,new_Plus_rollouts=0))


def dispatch():
    assert_training_allowed()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not PLAN.exists() and not freeze():
            return
        p=checked(); path=OUT/'submission.json'
        assert not path.exists()
        job=submit(['--time-min=05:45:00',str(BASE/'TRAIN_GPU.sbatch')])
        if job is not None:
            write(path,dict(utc=now(),training_job=job,cpu_job=os.environ['SLURM_JOB_ID'],plan=p['identity_sha256']))
        else:
            write(OUT/'admission_status.json',dict(utc=now(),status='slurm_submission_limit'))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--dispatch',action='store_true')
    dispatch() if cli.parse_args().dispatch else train()
