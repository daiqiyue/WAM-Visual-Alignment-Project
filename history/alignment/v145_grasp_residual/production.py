"""Scale clean wrist residual supervision with the identical v143 detached schedule as control."""

import argparse
import fcntl
import json
import os
from pathlib import Path

import numpy as np
import torch

from v6.data import Windows
from v33.common import allocation,digest,now,sha,write
from v34.verify_training import same_values
from v67_arps.utils import fingerprint
from v84_head_fit.checkpoint import cpu_copy
from v92_checkpoint_io.checkpoint import load,save
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v107_action_key_main.common import assert_training_allowed
from v110_key_selected_evaluation.dispatch_ood import observe,submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v121_adapter_interpolation import evaluation as reference
from v124_future_noise_medoid.screen import checked as native_plan,restore
from v136_wrist_local_tracking.qualify import check_resume
from v143_spatial_grasp_policy.qualify import checked as schedule_checked

from .prepare import BASE,TARGETS,key
from .qualify import SpatialResidual,action_validation,features,final_geometry,initialize_optimizer,ridge_parameters,update
from .storage import ASSETS,TRAIN_BYTES,capacity


OUT=BASE/'production'
PLAN=OUT/'plan.json'
MILESTONES=(7500,10000)


def freeze():
    assert not PLAN.exists()
    verification=BASE/'verified.json'
    verified=read(verification)
    registration_path=BASE/'qualification_submission.json'
    registration=read(registration_path)
    assert observe(registration['verify_job'])==('COMPLETED','0:0') and registration['GPU_job']==verified['job']
    assert verified['eligible_for_matched_training'] and verified['exact_historical_action_video_prefix']==128
    qualification=BASE/f"GPU_{verified['job']}/completed.json"
    assert sha(qualification)==verified['stored_source_sha256'] and observe(verified['job'])==('COMPLETED','0:0')
    target=read(TARGETS);schedule=schedule_checked()
    assert target['matched_v143_schedule']==schedule['identity_sha256'] and target['clean_only']
    assert target['future_delay_is_not_a_predictor'] is True
    control=BASE.parent/'v143_spatial_grasp_policy/production'
    control_source=read(control/'submission.json')
    assert control_source['plan']==read(control/'plan.json')['identity_sha256']
    assert sha(BASE.parent/'v143_spatial_grasp_policy/plan.json')==read(control/'plan.json')['sources'][str(BASE.parent/'v143_spatial_grasp_policy/plan.json')]
    manifest,protocol=reference.checked()
    assert read(control/'plan.json')['case_ids']==manifest['case_ids']
    with storage_snapshot_lock():
        space=capacity();write(OUT/'capacity.json',space)
        if not space['admitted']:
            write(OUT/'admission_status.json',dict(utc=now(),status='storage_wait',forecast=space['projected_bytes']))
            return False
        files=(Path(__file__),BASE/'storage.py',BASE/'TRAIN_GPU.sbatch',BASE/'qualify.py',TARGETS,verification,registration_path,
               qualification,control/'plan.json',control/'submission.json',reference.MANIFEST)
        p=dict(utc=now(),native=schedule['native_sha256'],start=5000,end=10000,milestones=list(MILESTONES),
               qualification=str(qualification),schedule=schedule['identity_sha256'],
               weight=read(qualification)['weight'],matched_detached_job=control_source['jobs']['detached'],
               cases=manifest['case_ids'],protocol=protocol['identity_sha256'],retained_clean_only=True,
               capacity_sha256=sha(OUT/'capacity.json'),sources={str(f):sha(f) for f in files})
        p['identity_sha256']=digest(p);write(PLAN,p)
    return True


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(k)==v for k,v in p['sources'].items()) and p['retained_clean_only']
    assert sha(OUT/'capacity.json')==p['capacity_sha256']
    return p


def checkpoint(rt,head,opt,head_opt,data,p,where,position,validation):
    metrics=where/f'validation_{position}.json';write(metrics,validation)
    private=dict(head=cpu_copy(head.state_dict()),optimizer=cpu_copy(head_opt.state_dict()),step=position)
    folder=ASSETS/'training'/where.name
    with storage_snapshot_lock():
        cap=capacity();write(where/f'capacity_{position}.json',cap);assert cap['admitted']
        cp=save(folder/f'step_{position}.pt.gz',rt,opt,position,data.coverage_report(),p)
        aux=folder/f'head_{position}.pt';temp=aux.with_suffix('.partial')
        assert not aux.exists()
        with temp.open('xb') as stream:torch.save(private,stream)
        temp.replace(aux)
        assert used_bytes(ASSETS/'training')<=TRAIN_BYTES
    before=fingerprint(rt.model);loaded=load(cp,rt,p,opt)
    assert loaded['step']==position and fingerprint(rt.model)==before and rt.teacher is None
    assert same_values(private,torch.load(aux,weights_only=True,map_location='cpu'))
    return dict(step=position,receipt=cp,fingerprint=before,auxiliary=str(aux),auxiliary_sha256=sha(aux),
                validation=str(metrics),validation_sha256=sha(metrics),restored_exact=True)


def train():
    device=allocation();assert_training_allowed();assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=checked();schedule=schedule_checked();source=read(TARGETS);qualification=read(p['qualification'])
    assert schedule['identity_sha256']==p['schedule']==source['matched_v143_schedule']
    native=native_plan();assert native['checkpoint_sha256']==p['native']
    out=OUT/f"GPU_{os.environ['SLURM_JOB_ID']}";out.mkdir()
    rt=restore(out/'runtime',native)
    pose_source,hold=(source['data'][name] for name in ('train','validation'))
    projection=torch.randn((2048,32),generator=torch.Generator().manual_seed(142))/32**.5
    frozen,_=features(rt,projection.cuda(),pose_source,'train')
    regression=ridge_parameters(frozen,np.array([r['residual_tokens'] for r in pose_source]))
    with torch.random.fork_rng(devices=[]):
        head=SpatialResidual(projection,*regression).cuda()
    opt=initialize_optimizer(rt);head_opt=torch.optim.AdamW(head.parameters(),lr=2e-4,weight_decay=.001)
    labels={key(r):r for r in pose_source}; data=Windows('train')
    expected=qualification['results']['aligned']['updates'];points=[]
    with (out/'updates.jsonl').open('x',buffering=1) as stream:
        for i,rule in enumerate(schedule['schedule']):
            label=labels[key(rule['label'])] if rule['label'] else None
            inspect=i<len(expected) and expected[i]['gradient'] is not None
            row=update(rt,head,opt,head_opt,data.at(rule['window']),rule,label,p['weight'],True,inspect)
            if i<len(expected):assert row==expected[i],(i,'exact qualification replay')
            stream.write(json.dumps(row)+'\n')
            step=row['step']
            if step%100==0:
                write(out/'progress.json',dict(utc=now(),step=step))
                print('FULL_GRASP_RESIDUAL',step,row['action'],row['auxiliary'],flush=True)
            if step in MILESTONES:
                val=dict(actions=action_validation(rt,schedule['hold_action']),geometry=final_geometry(rt,head,hold))
                ref=[Windows('validation').spec(schedule['hold_action'][0])]
                exact=dict(p,train=[step-1])
                assert check_resume(rt,head,opt,head_opt,data,ref,exact)
                points.append(checkpoint(rt,head,opt,head_opt,data,p,out,step,val))
    coverage=data.coverage_report();assert coverage['unique_episodes']==308 and rt.teacher is None
    write(out/'completed.json',dict(utc=now(),node=device['NodeList'],plan=p['identity_sha256'],status='complete_clean_grasp_residual',
           coverage=coverage,checkpoint_points=points,new_updates=5000,teacher_or_head_in_policy=False,Plus_training=0,
           qualification_prefix_replayed=len(expected),updates_sha256=sha(out/'updates.jsonl')))


def dispatch():
    assert_training_allowed();assert not os.environ.get('CUDA_VISIBLE_DEVICES');OUT.mkdir(exist_ok=True)
    with (OUT/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not PLAN.exists() and not freeze():return
        p=checked();path=OUT/'submission.json';assert not path.exists()
        job=submit(['--time-min=02:30:00',str(BASE/'TRAIN_GPU.sbatch')])
        if job:write(path,dict(utc=now(),training_job=job,cpu_job=os.environ['SLURM_JOB_ID'],plan=p['identity_sha256']))
        else:write(OUT/'admission_status.json',dict(utc=now(),status='submission_slot_wait'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--dispatch',action='store_true')
    dispatch() if parser.parse_args().dispatch else train()
