"""Test replacing four centre sites by full clean silhouettes in motion supervision."""

from collections import defaultdict
from functools import partial
import json
import os
from pathlib import Path
from statistics import mean, median
import sys
from unittest.mock import patch

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import read, slurm_done
from v177_cross_view_action_alignment.production import native, schedule
from v188_inference_grounded_policy import production as grounding
from v189_action_attention_intent import probe as intent
from v191_motion_choice_policy import production as centre
from v201_clean_foreground_support import masks


BASE = Path(__file__).resolve().parent
PLAN = BASE/'plan.json'
SHORT = 512
ARMS = ('four_sites', 'silhouette')


def silhouettes():
    proof_path = masks.BASE/'verified.json'
    proof = read(proof_path)
    assert proof['plan'] == masks.checked()['identity_sha256'] and proof['original_clean_only']
    selected = {}
    for path,checksum in proof['sources'].items():
        assert sha(path)==checksum
        receipt=read(path)
        assert sha(receipt['coverage'])==receipt['coverage_sha256']
        with np.load(receipt['coverage'],allow_pickle=False) as f:
            cover=f['coverage']
        for row,grid in zip(receipt['rows'],cover,strict=True):
            if row['camera']!='wrist_image':
                continue
            key=(row['split'],row['episode'],row['frame'],row['object'])
            assert key not in selected and grid.sum()>0
            selected[key]=grid
    return proof_path,selected


def prepare():
    from v203_foreground_attention_audit import audit

    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not PLAN.exists()
    tests()
    audit_job=(audit.BASE/'recovery_audit_job.txt').read_text().strip()
    slurm_done(audit_job)
    observed_path=audit.BASE/'verified.json'
    observed=read(observed_path)
    observed_bounds=observed['by_original_episode']['dense_minus_coarse_rank']['episode95']
    assert observed['original_clean_only'] and observed_bounds[0][0]>0
    previous=centre.checked()
    source=Path(previous['clean_pairs'])
    target=read(source)
    proof, gridded=silhouettes()
    sets={}
    for split, labels in target['rows'].items():
        selected=[]
        for row in labels:
            w=row['window']
            assert w['split']==split
            keys=[(split,w['episode_index'],w['frame'],spec['name']) for spec in row['objects']]
            if not all(k in gridded for k in keys):
                continue
            packed=np.stack([gridded[k] for k in keys]).tolist()
            selected.append(dict(row,silhouettes=packed,sites=intent.support(row).tolist()))
        sets[split]=selected
    assert [(r['window']['episode_index'],r['window']['frame']) for r in sets['validation']]==[(r['episode'],r['frame']) for r in observed['rows']]
    demos={s:{r['window']['episode_index'] for r in rows} for s,rows in sets.items()}
    assert not demos['train'] & demos['validation']
    reference=read(native.HISTORICAL)
    matched=schedule(reference,sets['train'])[:SHORT]
    calib={}
    for row in sets['train']:
        k=(row['window']['task_index'],row['second_moves'])
        if k not in calib or digest([205,row['window']])<digest([205,calib[k]['window']]):
            calib[k]=row
    source_paths=(Path(__file__),BASE/'TRAIN_GPU.sbatch',BASE/'audit.py',BASE/'AUDIT_CPU.sbatch',source,
                  observed_path,proof,centre.PLAN,native.HISTORICAL,Path(intent.first.__file__),
                  Path(grounding.__file__),Path(intent.spatial.__file__))
    p=dict(utc=now(),original_clean_only=True,base_sha=previous['base_sha'],validation=previous['validation'],
           verification_initial=str(observed_path),clean_pairs=sets,schedule=matched,train_calibration=list(calib.values()),
           unique_episodes={s:len(group) for s,group in demos.items()}, common_coefficient_rule='0.1 times median action-to-aux memory gradient ratio over both supports and training-only calibration windows',
           source_sha256={str(f):sha(f) for f in source_paths})
    p['identity_sha256']=digest(p)
    write(PLAN,p)
    print({split:len(rows) for split,rows in sets.items()},p['unique_episodes'],flush=True)


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['original_clean_only'] and all(sha(f)==h for f,h in p['source_sha256'].items())
    return p


def support_log_mass(log_probability, mask):
    import torch

    target=torch.as_tensor(mask,device=log_probability.device,dtype=log_probability.dtype)
    assert target.shape==(2,196)
    log_weight=target.log()
    return (log_probability + log_weight).logsumexp(-1) - log_weight.logsumexp(-1)


def targets(label, arm):
    if arm=='silhouette':
        return label['silhouettes']
    assert arm=='four_sites'
    mask=np.zeros((2,196),dtype=np.uint16)
    np.put_along_axis(mask,np.asarray(label['sites']),1,axis=1)
    return mask


def tests():
    import torch

    uniform=torch.zeros(196,requires_grad=True)
    mask=np.zeros((2,196),dtype=np.uint16)
    mask[0,3]=4;mask[1,16:19]=[2,3,6]
    s=support_log_mass(uniform.log_softmax(-1),mask)
    torch.testing.assert_close(s[0],s[1])
    torch.nn.functional.softplus(s[1]-s[0]).backward()
    assert uniform.grad[3]<0 and bool((uniform.grad[16:19]>0).all())
    assert abs(float(uniform.grad.sum()))<1e-6


def objective(runtime, current, label, seed, *, arm):
    import torch.nn.functional as F

    hidden, meta=runtime.action_conditioning_pass(current,seed)
    assert not meta['GT_future_in_condition'] and meta['camera_order']==['external','wrist']
    memory=runtime.memories(hidden,current)
    q,k=intent.first.first_from_noise(runtime,current,memory,seed)
    distribution=intent.spatial.wrist_log_distribution(q,k,intent.spatial.first_reader(runtime).heads)
    scores=support_log_mass(distribution,targets(label,arm))
    active=int(label['second_moves'])
    return F.softplus(scores[1-active]-scores[active]),memory[0]


def calibrate(runtime, labels):
    import torch

    data=native.Windows('train')
    ratios={}
    runtime.train_mode()
    for arm in ARMS:
        result=[]
        for i,label in enumerate(labels):
            sample=data.at(label['window'])
            assert sample['split']=='train'
            action,memory=native.actor(runtime,sample,205000+i)
            force,=torch.autograd.grad(action,memory)
            aux,memory=objective(runtime,sample['current'],label,206000+i,arm=arm)
            pressure,=torch.autograd.grad(aux,memory)
            grounding.qualify.direct_wrist(pressure)
            ratio=float(force.float().norm()/pressure.float().norm())
            assert 0<ratio<1e8
            result.append(ratio)
        ratios[arm]=result
    return .10*median(v for seq in ratios.values() for v in seq),ratios


def validate(runtime,p):
    import torch

    runtime.model.eval()
    ds=native.Windows('validation')
    reader=intent.spatial.first_reader(runtime)
    actions,attention=[],[]
    with torch.no_grad():
        for index in p['validation']:
            sample=ds.get(index)
            pred=native.normalized_actions(runtime.predict_action(sample['current'],168000+index),runtime.adapter.stats)
            delta=np.abs(pred[:,:6]-sample['actions'][:,:6])
            gate=sample['action_mask'][:,:6].astype(bool)
            actions.append(dict(key=sample['key'],mae=float(delta[gate].mean()),first_four=float(delta[:4][gate[:4]].mean())))
        for label in p['clean_pairs']['validation']:
            w=label['window']
            obs=ds.at(w)['current']
            seed=189000+10000*w['episode_index']+w['frame']
            with intent.spatial.capture(reader) as seen:
                runtime.predict_action(obs,seed)
            assert seen['mask']==[True]*4
            distribution=intent.spatial.wrist_log_distribution(seen['q'][0],seen['k'][0],reader.heads)
            active=int(label['second_moves'])
            scores={a:support_log_mass(distribution,targets(label,a)) for a in ARMS}
            gaps={a:float(v[active]-v[1-active]) for a,v in scores.items()}
            attention.append(dict(window=w,gaps=gaps,dense_pair_error=float(np.logaddexp(0,-gaps['silhouette']))))
    return dict(action=actions,attention=attention,action_mae=mean(r['mae'] for r in actions),
                first_four=mean(r['first_four'] for r in actions))


def run():
    import torch

    from v92_checkpoint_io.checkpoint import load

    device=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    native.assert_training_allowed()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p=checked()
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    runtime=native.restore(out/'runtime',native.native_plan())
    origin,checkpoint=native.pinned_model('none')
    opt=native.optimizer(runtime)
    assert checkpoint['sha256']==p['base_sha'] and load(checkpoint['receipt'],runtime,origin,opt)['step']==5000
    assert runtime.teacher is None
    start=native.fingerprint(runtime.model)
    initial=validate(runtime,p)
    weight,ratios=calibrate(runtime,p['train_calibration'])
    assert native.fingerprint(runtime.model)==start
    write(out/'initial.json',dict(validation=initial,weight=weight,ratios=ratios,fingerprint=start))
    completed={}
    for arm in ARMS:
        assert load(checkpoint['receipt'],runtime,origin,opt)['step']==5000 and native.fingerprint(runtime.model)==start
        ds=native.Windows('train')
        path=out/f'{arm}_updates.jsonl'
        magnitude=None
        with patch.object(grounding.qualify,'objective',partial(objective,arm=arm)),path.open('x',buffering=1) as f:
            for specification in p['schedule']:
                line=grounding.update(runtime,opt,ds,specification,weight,magnitude is None)
                magnitude=magnitude or line['gradient']
                f.write(json.dumps(line)+'\n')
                if line['step']%64==0 or line['step']==5000+SHORT:
                    print('ACTUAL_UPDATE',arm,line['step'],flush=True)
        final=validate(runtime,p)
        with patch.object(native.recovery,'UPDATES',SHORT):
            restore=native.recovery.roundtrip(runtime,opt,ds,p)
        completed[arm]=dict(fingerprint=native.fingerprint(runtime.model),validation=final,restore=restore,
                            updates=SHORT,trace_sha256=sha(path),gradient=magnitude,coverage=ds.coverage_report())
        write(out/f'{arm}_completed.json',completed[arm])
    assert completed[ARMS[0]]['fingerprint']!=completed[ARMS[1]]['fingerprint']
    write(out/'completed.json',dict(utc=now(),job=os.environ['SLURM_JOB_ID'],node=device['NodeList'],
                 plan=p['identity_sha256'],arms=completed,initial_sha256=sha(out/'initial.json'),
                 equal_shared_weight=weight,original_clean_only=True,no_teacher_in_policy=True,new_rollouts=0,shared_writes=0))


if __name__=='__main__':
    prepare() if sys.argv[1:]==['--prepare'] else run()
