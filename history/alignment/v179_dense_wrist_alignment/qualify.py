"""Qualify full-grid wrist retrieval as a training loss on clean action memory."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
from statistics import median

import numpy as np

from v33.common import allocation,digest,now,sha,write
from v176_cross_view_object_correspondence import probe as stereo
from v178_dense_cross_view_retrieval import probe as dense
from v166_clean_object_motion_readout.probe import read,slurm_done

BASE=Path(__file__).resolve().parent
PLAN=BASE/'plan.json'


def loss(memory,centers,projection,alignment,geometric_xy):
    import torch
    from torch.nn import functional as F

    # Only current wrist values receive direct updates; external is the query target.
    query=stereo.local_features(memory,centers,projection)[:,0].detach()
    grid=memory.reshape(2,14,2,14,2048)[0,:,1].reshape(196,2048).float()
    ext=memory.reshape(2,14,2,14,2048)[0,:,0].reshape(196,2048).float().detach()
    wrist=F.layer_norm(grid,(2048,))@projection
    ref=F.layer_norm(ext,(2048,))@projection
    query=F.normalize(query-ref.mean(0),dim=1)@alignment
    visual=query@F.normalize(wrist-wrist.mean(0),dim=1).T
    grid_xy=torch.as_tensor(dense.GRID,device=memory.device,dtype=torch.float32)
    delta=grid_xy[None]-geometric_xy[:,None]
    logits=4*visual-delta.square().sum(-1)/(2*(2/14)**2)
    target=torch.as_tensor(centers,device=memory.device,dtype=torch.float32)[:,1]
    # Soft target on the four adjacent cells, with the same border convention.
    target=((target+.5)*14/256-.5).clamp(0,13)
    cells=grid_xy*14-.5
    mass=(1-(target[:,None]-cells[None]).abs()).clamp_min(0).prod(-1)
    weights=mass/mass.sum(1,keepdim=True)
    assert torch.isfinite(weights).all()
    return -(weights*F.log_softmax(logits,-1)).sum(-1).mean()


def direct_wrist(gradient):
    v=gradient.reshape(2,14,2,14,2048)
    assert bool(v[0,:,1].any()) and not bool(v[0,:,0].any()) and not bool(v[1].any())


def tests():
    import torch

    rng=torch.Generator().manual_seed(179)
    mem=torch.randn((1,784,2048),generator=rng,requires_grad=True)
    centers=[[[12.,45.],[255.,0.]],[[122.,160.],[120.,180.]]]
    proj=torch.randn(2048,8,generator=rng)/8**.5
    xy=torch.tensor([[.9,.1],[.45,.7]])
    value=loss(mem,centers,proj,torch.eye(8),xy);value.backward();direct_wrist(mem.grad)
    assert value.isfinite() and value>0
    return True


def freeze():
    proof=dense.BASE/'verified.json'; result=read(proof);slurm_done(result['job'])
    source=dense.BASE/f"GPU_{result['job']}"/'completed.json'
    assert sha(source)==result['sources_sha256'] and result['real_clean_only']
    values=result['validation']['all']; measured=values['geometry_and_visual']; base=values['geometry']
    assert measured['within_one_token']>base['within_one_token'] and measured['episode_macro_mean_px']<base['episode_macro_mean_px']
    assert not PLAN.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES') and tests()
    p=dense.read(dense.PLAN); old=read(p['source']);assert old['original_clean_only']
    sampled={}
    for r in old['rows']['train']:
        k=r['window']['task_index'];sampled.setdefault(k,r)
    assert len(sampled)==6
    include=(Path(__file__),BASE/'audit.py',BASE/'PROBE_GPU.sbatch',dense.PLAN,Path(p['source']),proof,source,Path(dense.__file__),Path(stereo.__file__))
    data=dict(utc=now(),original_clean_only=True,locked_source=p['source'],gradient_windows=list(sampled.values()),
              held_geometry_source=str(source),tests=True,source_sha256={str(f):sha(f) for f in include})
    data['identity_sha256']=digest(data);write(PLAN,data)


def run():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v124_future_noise_medoid.screen import checked,restore
    from v137_event_waypoint.mine import fit as ridge
    from v168_clean_object_motion_alignment import qualify as native

    node=allocation();assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=read(PLAN);assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['original_clean_only'] and all(sha(f)==h for f,h in p['source_sha256'].items())
    job=os.environ['SLURM_JOB_ID'];out=BASE/f'GPU_{job}';out.mkdir()
    rt=restore(out/'runtime',checked());rt.model.eval();before=fingerprint(rt.model)
    z=torch.randn((2048,64),generator=torch.Generator().manual_seed(17601)).cuda()/64**.5
    sample=read(p['locked_source'])['rows']['train'];ds=Windows('train');geo=[];query=[];match=[];target=[]; geometry_cal={}
    with torch.no_grad():
        for j,row in enumerate(sample):
            g,q,t,_=dense.readout_inputs(rt,ds,row,z,train=True,verify_reader=j==0)
            geo.extend(g);query.extend(q);match.extend(t);target.extend((np.asarray(row['centers'])[:,1]+.5)/256.)
            w=row['window'];geometry_cal[(w['episode_index'],w['frame'])]=g
        count=Counter(r['window']['episode_index'] for r in sample)
        weight=np.repeat([1./count[r['window']['episode_index']] for r in sample],2);weight/=weight.sum()
        mapping=stereo.fit_view(np.asarray(query),np.asarray(match),weight)
        matrix=torch.as_tensor(mapping,device='cuda',dtype=torch.float32)
    gx=np.stack(geo); gy=np.stack(target); mu=gx.mean(0); sigma=np.maximum(gx.std(0),.015)
    evaluation=np.vstack((mu,mu+np.diag(sigma)))
    read_geometry=ridge(gx,gy,evaluation); coeff=read_geometry[1:]-read_geometry[0]
    data=[];rt.train_mode()
    for i,r in enumerate(p['gradient_windows']):
        w=r['window'];item=ds.at(w);context=geometry_cal[(w['episode_index'],w['frame'])]
        found=read_geometry[0]+((context-mu)/sigma)@coeff
        assert np.allclose(found,ridge(gx,gy,context),atol=1e-10,rtol=0)
        geo_xy=np.clip(found,0.,1.)
        xy=torch.as_tensor(geo_xy,device='cuda',dtype=torch.float32)
        action,memory=native.actor(rt,item,179000+i)
        aux=loss(memory,r['centers'],z,matrix,xy)
        a,=torch.autograd.grad(action,memory,retain_graph=True)
        params=[v for v in rt.e.transformer.parameters() if v.requires_grad]
        region,*hidden=torch.autograd.grad(aux,[memory,*params],allow_unused=True)
        direct_wrist(region)
        vn=sum(float(v.float().square().sum()) for v in hidden if v is not None)**.5
        ratio=float(a.float().norm()/region.float().norm());assert ratio>0 and vn>0 and np.isfinite([ratio,vn]).all()
        data.append(dict(window=w,loss=float(aux.detach()),video_lora_norm=vn,action_to_aux_ratio=ratio,direct_wrist_only=True))
    assert fingerprint(rt.model)==before and rt.teacher is None
    write(out/'completed.json',dict(utc=now(),job=job,node=node['NodeList'],plan=p['identity_sha256'],scope='original train windows only',
          transform=mapping.tolist(),geometry=dict(mean=mu.tolist(),scale=sigma.tolist(),intercept=read_geometry[0].tolist(),weights=coeff.tolist()),
          calibration=.15*median(x['action_to_aux_ratio'] for x in data),gradients=data,weights_unchanged=True,
          training_updates=0,new_rollouts=0))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('mode',choices=('freeze','run','tests'));mode=p.parse_args().mode
    if mode=='tests':print(tests(),flush=True)
    elif mode=='freeze':freeze()
    else:run()
