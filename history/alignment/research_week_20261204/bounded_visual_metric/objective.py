"""Relational visual supervision on deployed K/V against a clean training anchor bank."""
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from scipy.linalg import solve

from .measure import N, PRIOR, read, sha


class AnchorGeometry:
    def __init__(self, raw, task, labels, stats, kind, device):
        def tensor(x):
            return torch.as_tensor(x,dtype=torch.float32,device=device).detach()
        views=[]
        self.centers=[];self.scales=[];self.offsets=[];self.view_scales=[]
        for view in range(2):
            prefix='view%d_'%view
            mu=stats[prefix+'task_'+kind]
            scale=stats[prefix+kind+'_scale']
            scaled=(raw[:,view].reshape(len(task),-1).astype('float64')-mu[task])/scale
            mean=scaled.mean(0)
            centered=scaled-mean
            denom=np.sqrt(2*np.square(centered).sum()/len(task))
            views.append(centered/denom)
            self.centers.append(tensor(mu));self.scales.append(tensor(scale))
            self.offsets.append(tensor(mean));self.view_scales.append(denom)
        z=np.concatenate(views,axis=1)
        kernel=z@z.T
        beta=solve(kernel+np.eye(len(task)),labels-labels.mean(0),assume_a='pos')
        squared_norm=float(np.linalg.eigvalsh(beta.T@kernel@beta)[-1])
        self.linear=tensor(z.T@beta/np.sqrt(squared_norm))
        self.raw_bank=tensor(z)
        self.delta_bank=self.raw_bank@self.linear
        self.bounded_bank=torch.cat((self.raw_bank,self.delta_bank),dim=-1)

    def encode(self,x,task):
        assert x.ndim>=3 and x.shape[:2]==(1,2)
        view_features=[]
        for v in range(2):
            z=(x[:,v].flatten(1).float()-self.centers[v][task])/self.scales[v]
            view_features.append((z-self.offsets[v])/self.view_scales[v])
        return torch.cat(view_features,dim=1)

    def bounded(self,raw):
        return torch.cat([raw,raw@self.linear],dim=-1)


def profiles(query,bank):
    # The common squared query norm cancels after subtracting the anchor average.
    dist=bank.square().sum(dim=1)-2*(query@bank.T).squeeze(0)
    centered=dist-dist.mean()
    if centered.norm().detach().item()<1e-8:
        raise ValueError('Degenerate within-task anchor distances')
    return F.normalize(centered,dim=0)


class RelationalAlignment:
    def __init__(self,device):
        self.device=torch.device(device)
        source=read(PRIOR/'plan.json')
        for k in ('windows','readout','statistics','features'):
            assert sha(source[k])==source['sources'][source[k]]
        windows=read(source['windows'])['samples']
        ep=np.array([w['spec']['episode_index'] for w in windows])
        task=np.array([w['spec']['task_index'] for w in windows])
        phase=np.array([w['phase']*(1 if i<N else 2) for i,w in enumerate(windows)])
        assert len(set(ep[:N]))==308 and not set(ep[:N])&set(ep[N:])
        # Only read expert action rows for anchor-training episodes.
        stats_action=read(source['statistics'])['franka']['action']
        low,high=np.asarray(stats_action['min']),np.asarray(stats_action['max'])
        labels=np.empty((N,48),dtype='float64')
        seen=set()
        for path,h in read(PRIOR/'CPU_7541608/receipt.json')['source_parquet_sha256'].items():
            eid=int(Path(path).stem.split('_')[-1])
            indices=np.flatnonzero(ep[:N]==eid)
            if not len(indices):
                continue
            assert sha(path)==h and eid not in seen
            seen.add(eid)
            table=pq.read_table(path,columns=['episode_index','frame_index','action'])
            assert np.all(table['episode_index'].to_numpy()==eid)
            assert np.array_equal(table['frame_index'].to_numpy(),np.arange(len(table)))
            for i in indices:
                sample=windows[i]['spec']
                assert sample['split']=='train'
                frame=sample['frame']
                raw=np.asarray(table['action'][frame:frame+8].to_pylist(),dtype=np.float32)
                assert raw.shape==(8,7)
                normalized=np.where(stats_action.get('mask',[True]*7),2*(raw-low)/np.maximum(high-low,1e-6)-1,raw)
                labels[i]=normalized[:,:6].astype('float32').ravel()
        assert seen==set(ep[:N]) and np.isfinite(labels).all()
        self.tasks=task[:N];self.episodes=ep[:N];self.phases=phase[:N]
        with np.load(source['features']) as a,np.load(source['readout']) as stats:
            self.teacher=AnchorGeometry(a['teacher_mean'][:N],self.tasks,labels,stats,'x',device)
            native=a['native_mean'][:N].transpose(0,2,1,3,4)
            self.student=AnchorGeometry(native,self.tasks,labels,stats,'y',device)

    def __call__(self,pooled,teacher,task,episode):
        assert not teacher.requires_grad
        assert pooled.shape[0]==teacher.shape[0]==1
        # No anchor from the current demonstration is a positive or negative.
        chosen=np.where((self.tasks==task)&(self.episodes!=episode))[0]
        assert len(chosen)>=36 and not any(self.episodes[chosen]==episode)
        take=torch.as_tensor(chosen,device=self.device)
        perm=np.arange(len(chosen))
        for stage in range(3):
            group=np.flatnonzero(self.phases[chosen]==stage)
            order=np.random.default_rng(4991+3*task+stage).permutation(group)
            perm[order]=np.roll(order,1)
        assert np.all(perm!=np.arange(len(perm))) and np.all(self.phases[chosen]==self.phases[chosen[perm]])
        with torch.autocast(self.device.type,enabled=False):
            raw=self.student.encode(pooled,task)
            student=profiles(raw,self.student.raw_bank[take])
            with torch.no_grad():
                tv=self.teacher.encode(teacher,task)
                raw_target=profiles(tv,self.teacher.raw_bank[take])
                bounded=profiles(self.teacher.bounded(tv),self.teacher.bounded_bank[take])
                native=profiles(self.student.bounded(raw.detach()),self.student.bounded_bank[take])
                targets={'raw_teacher':raw_target,'bounded_teacher':bounded,
                         'shuffled_anchor':bounded[torch.as_tensor(perm,device=self.device)],
                         'bounded_native_initialization':native}
            loss={name:1-torch.dot(student,t) for name,t in targets.items()}
            assert all(torch.isfinite(v) for v in loss.values())
            return loss,len(chosen)
