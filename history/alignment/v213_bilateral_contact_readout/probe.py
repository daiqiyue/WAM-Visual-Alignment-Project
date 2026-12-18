"""Isolate visual information about contact sites within already located clean objects."""

from collections import defaultdict
import os
from pathlib import Path
import sys

import numpy as np

from v33.common import allocation,digest,now,sha,write
from v124_future_noise_medoid import screen
from v166_clean_object_motion_readout.probe import read,slurm_done
from v184_query_free_wrist_policy import production as anchor_policy
from v204_local_foreground_alignment.extract import grids
from v209_temporal_foreground_correspondence.extract import pool
from v212_clean_bilateral_grasp_targets import labels


BASE=Path(__file__).resolve().parent
PLAN=BASE/'plan.json'
GRID=14
DIM=64
SEED=21301
YX=(np.stack(np.unravel_index(np.arange(196),(14,14)),axis=-1).astype(np.float64)+.5)/14


def target_geometry(row,proprio):
    ids,mass=(np.asarray(v) for v in row['mask'])
    pts=YX[ids][:,::-1]
    w=mass/mass.sum()
    center=w@pts
    dist=pts-center
    cov=(dist.T*w)@dist
    # The same independently registered object mask and gripper state are
    # available to both diagnostic readouts. Neither uses the contact labels.
    return np.r_[center,cov[0,0],cov[1,1],cov[0,1],np.log(w.size),np.log(mass.sum()),
                 proprio,np.eye(10)[row['task']]]


def prepare(completed):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not PLAN.exists()
    slurm_done(completed)
    proof=labels.BASE/'verified.json'
    data=read(proof)
    assert data['plan']==labels.checked()['identity_sha256'] and data['original_clean_only']
    assert data['new_rgb_inputs']==data['new_rollouts']==data['policy_updates']==0
    assert all(sha(f)==h for f,h in data['sources'].items())
    p=anchor_policy.checked()
    precursor=anchor_policy.OUT/'GPU_7205171'/'completed.json'
    base=read(precursor);slurm_done(base['job'])
    assert base['plan']==p['identity_sha256'] and base['no_teacher_in_policy'] and base['original_clean_only']
    rows={}
    for split in ('train','validation'):
        pool_by_episode=defaultdict(list)
        for row in data['rows'].get(split,[]):
            pool_by_episode[row['episode']].append(row)
        fixed=[]
        for episode,examples in sorted(pool_by_episode.items()):
            groups={}
            for r in sorted(examples,key=lambda x:(x['event']-x['frame'],x['frame'])):
                groups.setdefault((r['event'],r['object']),r)
            for r in sorted(groups.values(),key=lambda r:digest([213,episode,r['event'],r['object']]))[:4]:
                fixed.append(r)
        rows[split]=fixed
    groups={part:{r['episode'] for r in seq} for part,seq in rows.items()}
    assert not groups['train'] & groups['validation']
    if len(groups['train'])<3 or not groups['validation']:
        write(BASE/'not_submitted.json',dict(utc=now(),reason='underidentified_episode_split',
              actual_episodes={k:len(v) for k,v in groups.items()},contact_source_sha256=sha(proof)))
        return False
    assets=(Path(__file__),BASE/'PROBE_GPU.sbatch',BASE/'validate.py',BASE/'spatial.py',BASE/'VERIFY_CPU.sbatch',proof,
            labels.PLAN,precursor,anchor_policy.PLAN)
    plan=dict(utc=now(),records=rows,data_receipt=str(proof),original_clean_only=True,
              no_teacher_or_contact_points_in_visual_forward=True,checkpoint=base['point'],checkpoint_plan=str(anchor_policy.PLAN),
              coverage={k:dict(episodes=len(groups[k]),contact_frames=len(seq)) for k,seq in rows.items()},
              sources={str(f):sha(f) for f in assets})
    plan['identity_sha256']=digest(plan)
    write(PLAN,plan)
    print(plan['coverage'],flush=True)
    return True


def checked():
    plan=read(PLAN)
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert plan['original_clean_only'] and all(sha(f)==h for f,h in plan['sources'].items())
    return plan


def run():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v157_clean_carried_regions.probe import assert_reader

    device=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    plan=checked()
    job=os.environ['SLURM_JOB_ID']
    out=BASE/f'GPU_{job}';out.mkdir()
    agent=screen.restore(out/'runtime',screen.checked())
    checkpoint=plan['checkpoint']
    assert load(checkpoint['receipt'],agent,read(plan['checkpoint_plan']))['step']==10000
    initial=fingerprint(agent.model)
    assert initial==checkpoint['fingerprint'] and agent.teacher is None
    agent.model.eval()
    project=torch.randn((2048,DIM),generator=torch.Generator().manual_seed(SEED)).cuda()/DIM**.5
    outputs={}
    with torch.no_grad():
        for phase,rows in plan['records'].items():
            ds=Windows(phase)
            cache={}
            geo=[];visual=[];shifted=[];dense=[]
            for i,row in enumerate(rows):
                ep,frame,task=(row[k] for k in ('episode','frame','task'))
                key=ep,frame
                if key not in cache:
                    w=dict(episode_index=ep,task_index=task,frame=frame,split=phase)
                    item=ds.at(w);current=item['current'];seed=213000+2000*ep+frame
                    hidden,meta=agent.action_conditioning_pass(current,seed)
                    assert not meta['GT_future_in_condition'] and meta['camera_order']==['external','wrist']
                    feature=agent.memories(hidden,current)[0]
                    if i==0:
                        assert_reader(agent,item,seed,feature)
                    cache[key]=(grids(feature,project)[1].cpu(),current.proprio)
                wrist,state=cache[key]
                geo.append(target_geometry(row,state))
                unmatched=wrist.reshape(GRID,GRID,DIM).roll((5,7),dims=(0,1)).reshape_as(wrist)
                visual.append(pool(wrist,row['mask']).numpy())
                shifted.append(pool(unmatched,row['mask']).numpy())
                dense.append(wrist.numpy().astype(np.float16))
                if (i+1)%100==0:
                    print('CONTACT_FEATURES',phase,i+1,flush=True)
            path=out/f'{phase}.npz'
            np.savez_compressed(path,geometry=np.asarray(geo),visual=np.asarray(visual),shifted=np.asarray(shifted),
                                dense=np.asarray(dense))
            outputs[phase]=dict(path=str(path),sha256=sha(path),rows=digest(rows))
    assert fingerprint(agent.model)==initial
    write(out/'completed.json',dict(utc=now(),job=job,node=device['NodeList'],plan=plan['identity_sha256'],
                 assets=outputs,original_clean_only=True,unchanged_native_model=True,policy_updates=0,new_rollouts=0))


def dispatch(audit_job):
    from v110_key_selected_evaluation.dispatch_ood import submit

    if not prepare(audit_job):
        return
    job=submit(['--dependency=afterok:'+os.environ['SLURM_JOB_ID'],'--kill-on-invalid-dep=yes',str(BASE/'PROBE_GPU.sbatch')])
    assert job
    validation=submit(['--dependency=afterok:'+job,'--kill-on-invalid-dep=yes',str(BASE/'VERIFY_CPU.sbatch'),job])
    assert validation
    write(BASE/'worker_submission.json',dict(utc=now(),gpu=job,audit=validation,clean_replay_audit=audit_job,native_head_unchanged=True))


if __name__=='__main__':
    dispatch(sys.argv[2]) if sys.argv[1:2]==['--dispatch'] else run()
