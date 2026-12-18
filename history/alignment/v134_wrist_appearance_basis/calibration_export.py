"""Reproduce the qualified clean fit and export the exact deployment coefficients."""

import os
from pathlib import Path

import numpy as np
import torch

from v6.data import Windows
from v33.common import allocation, digest, now, sha, write
from v67_arps.utils import fingerprint
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v124_future_noise_medoid.consensus import normalized_actions
from v124_future_noise_medoid.screen import checked as native_plan, losses, restore

from .screen import BASE, PLAN, QUANTILE, RANK, Correction, identify_subspace, read, self_test, vector


class Readout:
    def __init__(self, runtime, correction):
        self.original=runtime.memories
        self.correction=correction
        self.events=[]

    def __call__(self, features, current):
        memory=self.original(features,current)
        if not self.correction.enabled:
            return memory
        adjusted,record=self.correction.memories(features[17],memory,current.instruction)
        self.events.append(record)
        return adjusted


@torch.no_grad()
def fit(rt,p):
    data=Windows('train')
    anchors,agree,differ={},[],[]
    for i,pair in enumerate(p['basis']):
        output=[]
        for role in ('anchor','positive','negative'):
            current=data.at(pair[role])['current']
            features,meta=rt.action_conditioning_pass(current,134000+pair['index'])
            assert not meta['GT_future_in_condition']
            output.append(vector(features[17]).cpu().numpy())
            if role=='anchor':
                anchors.setdefault(current.instruction,[]).append(output[-1])
        a,b,c=output;agree.append(a-b);differ.append(a-c)
        if (i+1)%50==0:print('REPLAY_CLEAN_PAIRS',i+1,flush=True)
    matrix,eigen=identify_subspace(agree,differ,RANK)
    centers={k:torch.as_tensor(np.median(v,axis=0),device='cuda') for k,v in anchors.items()}
    basis=torch.as_tensor(matrix,device='cuda')
    magnitudes=[]
    for row in p['radius']:
        current=data.at(row)['current']; h,meta=rt.action_conditioning_pass(current,600000+row['episode_index'])
        assert not meta['GT_future_in_condition']
        magnitudes.append(float(((vector(h[17])-centers[current.instruction])@basis).norm()))
    assert data.coverage_report()['unique_episodes']==308 and len(centers)==10
    return Correction(basis,centers,float(np.quantile(magnitudes,QUANTILE))),eigen


@torch.no_grad()
def replay(runtime,guard,baseline):
    hook=Readout(runtime,guard);runtime.memories=hook
    data=Windows('validation')
    for expected in baseline['rows']:
        index=expected['index'];sample=data.get(index);current=sample['current'];seed=900+index
        guard.enabled=False;original=runtime.predict_action(current,seed)
        guard.enabled=True;after=runtime.predict_action(current,seed)
        a,b=[losses(normalized_actions(x,runtime.adapter.stats),sample['actions'],sample['action_mask']) for x in (original,after)]
        assert (a[0],a[1],b[0],b[1])==tuple(expected[k] for k in ('native_MAE','native_first4','guard_MAE','guard_first4')),index
        assert hook.events[-1]=={k:expected[k] for k in ('alpha','distance','features_changed')},index
        assert (not np.array_equal(original,after))==expected['action_changed']
    assert len(hook.events)==142


def load_coefficients(path):
    with np.load(path,allow_pickle=False) as source:
        assert set(source.files)=={'basis','names','centers','radius'}
        names=source['names']; values=source['centers']; matrix=source['basis']; radius=float(source['radius'])
        assert names.shape==(10,) and values.shape==(10,4096) and matrix.shape==(4096,RANK)
        assert len(set(names))==10 and radius>0 and np.isfinite(values).all() and np.isfinite(matrix).all()
        return Correction(torch.as_tensor(matrix,device='cuda'),
                          {str(k):torch.as_tensor(v,device='cuda') for k,v in zip(names,values,strict=True)},radius)


@torch.no_grad()
def run():
    from .development import ASSETS, OUT, checked, total_capacity

    device=allocation();assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    lock,_=checked();p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['tests']==self_test() and all(sha(k)==v for k,v in p['source_sha256'].items())
    source=Path(lock['clean_receipt']);baseline=read(source)
    assert device['NodeList']==baseline['node']
    job=os.environ['SLURM_JOB_ID'];out=OUT/f'export_{job}';out.mkdir()
    base=native_plan();assert p['native']==base['checkpoint_sha256']
    rt=restore(out/'runtime',base);before=fingerprint(rt.model)
    correction,eigen=fit(rt,p)
    assert correction.radius==baseline['radius'] and eigen==baseline['fit_eigenvalues']
    replay(rt,correction,baseline)
    assert rt.teacher is None and fingerprint(rt.model)==before
    names=sorted(correction.centers)
    with storage_snapshot_lock():
        cap=total_capacity();assert cap['admitted']
        ASSETS.mkdir(parents=True,exist_ok=True)
        file=ASSETS/'clean_coefficients.npz';temp=file.with_suffix('.tmp.npz')
        assert not file.exists() and not temp.exists()
        np.savez(temp,basis=correction.basis.cpu().numpy(),names=np.asarray(names),
                 centers=np.stack([correction.centers[k].cpu().numpy() for k in names]),radius=np.asarray(correction.radius))
        temp.replace(file)
        loaded=load_coefficients(file)
        assert torch.equal(loaded.basis,correction.basis) and loaded.radius==correction.radius
        assert all(torch.equal(correction.centers[k],loaded.centers[k]) for k in names)
        record=dict(utc=now(),job=job,status='verified_clean_fit_replayed_frozen',eval_plan_sha256=lock['identity_sha256'],
                    qualified_clean_receipt_sha256=sha(source),path=str(file),sha256=sha(file),size=file.stat().st_size,
                    matched_validation_windows=142,independent_rollouts=0,clean_only=True)
        write(out/'completed.json',record)
    print(record,flush=True)


if __name__=='__main__':
    run()
