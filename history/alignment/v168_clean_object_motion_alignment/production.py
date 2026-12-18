"""After qualification, train the one new clean endpoint against the exact archived control."""

from argparse import ArgumentParser
import fcntl
import json
import os

import numpy as np
import torch

from v33.common import SHARED, allocation, digest, now, sha, write
from v92_checkpoint_io.checkpoint import load, save
from v98_native_relation_qualification.qualify import state
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v121_adapter_interpolation import evaluation as reference
from v154_wrist_metric_correspondence.storage import TRAIN_BYTES, EVAL_BYTES
from v159_carried_region_alignment.capacity import measure
from v163_correspondence_consensus import development as consensus
from v34.verify_training import same_values
from v166_clean_object_motion_readout import probe
from .qualify import (BASE, HISTORICAL, PLAN as SHORT, START, STEPS, Windows, calibrate, fingerprint,
                      fit_head, native_plan, optimizer, pinned_model, read, restore, update, validate,
                      assert_training_allowed)


OUT=BASE/'production'
PLAN=OUT/'plan.json'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v168_clean_object_motion_alignment'
END=10000


def capacity():
    base=measure()
    consensus_remaining=max(0,consensus.LIMIT-used_bytes(consensus.ASSETS))
    own={part:max(0,limit-used_bytes(ASSETS/part)) for part,limit in (('training',TRAIN_BYTES),('evaluation',EVAL_BYTES))}
    forecast=base['projected_bytes']+consensus_remaining+sum(own.values())
    return dict(utc=now(),cap=base['cap'],projected_bytes=forecast,admitted=forecast<=base['cap'],
                prior=base,consensus_reservation_remaining=consensus_remaining,own=own)


def checked():
    p=read(PLAN);assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['original_clean_only'] and all(sha(k)==h for k,h in p['sources'].items())
    return p


def admit():
    assert_training_allowed()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT/'dispatch.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (OUT/'submission.json').exists()
        receipt=BASE/'verified.json'; verdict=read(receipt)
        if not verdict['qualified']:
            write(OUT/'admission.json',dict(status='short_run_not_qualified',audit_sha256=sha(receipt)));return
        short=read(SHORT); job=verdict['job']; directory=BASE/f'GPU_{job}'
        record=directory/'completed.json';trace=directory/'object_motion.jsonl';initial=directory/'initial.json'
        proof=read(record);assert observe(job)==('COMPLETED','0:0') and sha(record)==verdict['source_sha256']
        assert proof['plan']==short['identity_sha256'] and sha(trace)==proof['results']['object_motion']['trace_sha256']
        manifest,protocol=reference.checked(); historical=read(HISTORICAL)
        assert historical['protocol']==protocol['identity_sha256']
        sources=(SHORT,receipt,record,trace,initial,HISTORICAL,reference.MANIFEST,BASE/'production.py',BASE/'TRAIN_GPU.sbatch')
        OUT.mkdir(exist_ok=True)
        with storage_snapshot_lock():
            space=capacity();write(OUT/'capacity_at_admission.json',space)
            if not space['admitted']:
                write(OUT/'admission.json',dict(status='space_unavailable',capacity=sha(OUT/'capacity_at_admission.json')));return
            p=dict(utc=now(),start=START,end=END,short=short['identity_sha256'],trace=str(trace),initial=str(initial),
                   cases=manifest['case_ids'],protocol=protocol['identity_sha256'],control=historical['control'],
                   original_clean_only=True,sources={str(f):sha(f) for f in sources})
            p['identity_sha256']=digest(p);write(PLAN,p)
            train=submit([str(BASE/'TRAIN_GPU.sbatch')]); assert train is not None
            write(OUT/'submission.json',dict(utc=now(),training_job=train,plan=p['identity_sha256']))


def train():
    dev=allocation();assert_training_allowed();assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=checked(); short=read(SHORT);assert p['short']==short['identity_sha256']
    job=os.environ['SLURM_JOB_ID']; out=OUT/f'GPU_{job}';out.mkdir()
    rt=restore(out/'runtime',native_plan());base, cp=pinned_model('none');opt=optimizer(rt)
    assert cp['sha256']==short['base_5k_sha256'] and load(cp['receipt'],rt,base,opt)['step']==START and rt.teacher is None
    data=read(probe.PLAN);train_rows=data['rows']['train'];names=sorted({r['object'] for r in train_rows});labels=[r for r in data['rows']['validation'] if r['object'] in names]
    projection=torch.randn((2048,32),generator=torch.Generator().manual_seed(16600)).cuda()/32**.5
    head=fit_head(rt,train_rows,names,projection)
    initial=read(p['initial']);assert validate(rt,short,labels,names,projection,head)==initial['validation']
    chosen=sorted((r for r in train_rows if r['moves']),key=lambda r:digest(['v168_weight',r['window']]))[:8]
    scale,ratios=calibrate(rt,chosen,names,projection,head)
    assert scale==initial['scale'] and ratios==initial['measured_gradient_ratios']
    assert load(cp['receipt'],rt,base,opt)['step']==START
    with open(p['trace']) as previous:
        exact=[json.loads(s) for s in previous]
    assert len(exact)==STEPS
    ds=Windows('train');stream=out/'updates.jsonl'; checked_gradient=False
    with stream.open('x',buffering=1) as f:
        for i,row in enumerate(short['schedule']):
            z=update(rt,opt,ds,row,scale,names,projection,head,not checked_gradient)
            checked_gradient=checked_gradient or z['gradient'] is not None
            if i<STEPS:assert exact[i]==z,(i,z['step'])
            f.write(json.dumps(z)+'\n')
            if z['step']%100==0:print('MOTION_ALIGNED_ACTUAL_UPDATES',z['step'],flush=True)
            if z['step'] in (7500,END):write(out/f"validation_{z['step']}.json",validate(rt,short,labels,names,projection,head))
    cover=ds.coverage_report();assert cover['split']=='train' and cover['unique_episodes']==308 and checked_gradient
    with storage_snapshot_lock():
        space=capacity();write(out/'capacity_at_save.json',space);assert space['admitted']
        point=save(ASSETS/'training'/'checkpoint_10000.pt.gz',rt,opt,END,cover,p)
        assert point['bytes']<=TRAIN_BYTES
    sample=Windows('validation').get(0)['current']; action=rt.predict_action(sample,19);original=state(rt,opt)
    with torch.no_grad():
        next(v for v in rt.model.parameters() if v.requires_grad).add_(.01)
        next(iter(opt.state.values()))['exp_avg'].add_(.02)
        torch.rand(3,device='cuda')
    assert load(point,rt,p,opt)['step']==END and same_values(state(rt,opt),original)
    assert np.array_equal(action,rt.predict_action(sample,19)) and len(rt.model.action_model.routing_trace)==32
    validation=out/f'validation_{END}.json'
    result=dict(step=END,receipt=point,full_restore_exact=True,fingerprint=fingerprint(rt.model),
                validation=str(validation),validation_sha256=sha(validation))
    write(out/'completed.json',dict(utc=now(),job=job,node=dev['NodeList'],plan=p['identity_sha256'],new_updates=END-START,
                                    coverage=cover,exact_short_prefix=STEPS,updates_sha256=sha(stream),point=result,
                                    no_teacher_in_policy=True,original_clean_only=True,new_rollouts=0))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('--train',action='store_true');args=cli.parse_args()
    train() if args.train else admit()
