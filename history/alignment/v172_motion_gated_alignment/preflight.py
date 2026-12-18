"""Reproduce the expanded frozen readout and test its gradient to the policy video LoRA."""

from argparse import ArgumentParser
import os
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
from torch.nn import functional as F

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import read, slurm_done
from v170_clean_motion_presence.probe import BASE as READOUT, PLAN as SOURCE


BASE = Path(__file__).resolve().parent
PLAN = BASE/'plan.json'
VERIFY = READOUT/'verified.json'


def standardize(x):
    mid = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0),.015)
    normalized = np.column_stack((np.ones(len(x)),(x-mid)/scale))
    return mid, scale, normalized


def fit(x,y):
    moves = y[:,3].astype(bool)
    mid, scale, z = standardize(x)

    def objective(weights):
        logit = z @ weights
        loss = np.logaddexp(0.,logit).mean()-np.mean(moves*logit)+.04*np.dot(weights[1:],weights[1:])
        grad = z.T@(expit(logit)-moves)/len(x)
        grad[1:] += .08*weights[1:]
        return loss,grad

    result = minimize(objective,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B')
    assert result.success and np.isfinite(result.x).all(), result.message
    pm, ps, active = standardize(x[moves]); n,d = active.shape
    penalty=np.eye(d)*.08; penalty[0,0]=0.
    motion = np.linalg.solve(active.T@active/n+penalty,active.T@y[moves,:3]/n)
    return mid,scale,result.x,pm,ps,motion


def predict(features,head):
    mid, scale, gate, active_mid, active_scale, motion = head
    p = torch.sigmoid(gate[0]+((features-mid)/scale)@gate[1:])
    delta = motion[0]+((features-active_mid)/active_scale)@motion[1:]
    return p.unsqueeze(-1)*delta,p


def tests():
    from v170_clean_motion_presence.probe import logistic
    from v137_event_waypoint.mine import fit as ridge_predict
    rng=np.random.default_rng(172)
    x=rng.normal(size=(200,6)); m=x[:,0]>0; y=np.column_stack((x[:,:3]*m[:,None],m))
    head=tuple(torch.from_numpy(v) for v in fit(x,y)); q=torch.from_numpy(x[:15].copy()).requires_grad_(True)
    delta,p=predict(q,head); midpoint,scale,_=standardize(x)
    expected=logistic((x-midpoint)/scale,m,(x[:15]-midpoint)/scale)
    assert np.allclose(p.detach().numpy(),expected,atol=1e-12)
    assert np.allclose(delta.detach().numpy(),expected[:,None]*ridge_predict(x[m],y[m,:3],x[:15]),atol=1e-12)
    F.smooth_l1_loss(delta,torch.from_numpy(y[:15,:3]),beta=.02).backward()
    assert bool(torch.isfinite(q.grad).all()) and float(q.grad.norm())>0
    return dict(gated_outputs_match_frozen_formula=True,fixture_has_gradient=True)


def freeze():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not PLAN.exists()
    source=read(SOURCE); verified=read(VERIFY); slurm_done(verified['job'])
    evidence=READOUT/f"GPU_{verified['job']}"/'completed.json'
    assert sha(evidence)==verified['source_sha256'] and source['original_clean_only'] and verified['no_policy_updates']
    assert all(sha(p)==h for p,h in source['sources'].items())
    candidates=source['rows']['train']
    samples=[]
    for phase in (False,True):
        for task in range(10):
            available=(r for r in candidates if r['moves']==phase and r['window']['task_index']==task)
            selected=min(available,key=lambda r:digest([172,r['window'],r['object']]),default=None)
            if selected is not None:samples.append(selected)
    assert len(samples)==20
    files=(Path(__file__),BASE/'audit.py',SOURCE,VERIFY,evidence)
    plan=dict(utc=now(),frozen_plan=str(SOURCE),locked_frozen_output=str(evidence),gradient_samples=samples,
              primary='reproduce all 876 frozen predictions; verify finite nonzero video LoRA and current-only direct auxiliary gradient',
              train_only='original clean LIBERO-10 training episodes',tests=tests(),
              sources={str(p):sha(p) for p in files})
    plan['identity_sha256']=digest(plan);write(PLAN,plan)


def features(state,row,names,memory,projection):
    from v168_clean_object_motion_alignment.qualify import design, pool

    known=torch.from_numpy(design(state,row,names)).to(device=memory.device,dtype=torch.float32)
    return torch.cat((known,pool(memory,projection)))


def extract(rt,projection,names,split,rows):
    from v168_clean_object_motion_alignment.qualify import Windows, current, design, pool, seed, truth

    ds=Windows(split);cache={};inputs=[];targets=[]
    for row in rows:
        k=seed(row)
        if k not in cache:
            item=ds.at(row['window']); state=item['current'].proprio.copy()
            cache[k]=state,pool(current(rt,item,k),projection).cpu().numpy()
            if len(cache)%500==0:print(split,len(cache),flush=True)
        state,visual=cache[k]
        inputs.append(np.r_[design(state,row,names),visual]); targets.append(np.r_[truth(state,row),row['moves']])
    return np.stack(inputs),np.stack(targets)


def run():
    from v67_arps.utils import fingerprint
    from v168_clean_object_motion_alignment.qualify import Windows, actor, assert_current, native_plan, restore, truth

    device=allocation(); assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    plan=read(PLAN);assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert all(sha(p)==h for p,h in plan['sources'].items())
    source=read(plan['frozen_plan']); reference=read(plan['locked_frozen_output'])
    assert reference['plan']==source['identity_sha256']
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}";out.mkdir()
    rt=restore(out/'runtime',native_plan());rt.model.eval();initial=fingerprint(rt.model)
    train=source['rows']['train'];names=sorted({r['object'] for r in train})
    val=[r for r in source['rows']['validation'] if r['object'] in names];assert val==reference['validation'] and len(val)==876
    projection=torch.randn((2048,32),generator=torch.Generator().manual_seed(16600)).cuda()/32**.5
    with torch.no_grad():
        x,y=extract(rt,projection,names,'train',train); raw=fit(x,y)
        q,known=extract(rt,projection,names,'validation',val)
        assert np.allclose(known,reference['truth'],atol=1e-10,rtol=0)
        head=tuple(torch.from_numpy(t).cuda().float() for t in raw)
        result,p=predict(torch.from_numpy(q).cuda().float(),head)
        delta=np.abs(torch.column_stack((result,p)).cpu().numpy()-np.asarray(reference['models']['reader_gated']))
        assert float(delta.max())<=2e-6
    params=[p for p in rt.e.transformer.parameters() if p.requires_grad]; assert params
    ds=Windows('train');rt.train_mode(); gradients=[]
    for i,row in enumerate(plan['gradient_samples']):
        item=ds.at(row['window']);s=item['current'].proprio
        fm,memory=actor(rt,item,170000+i)
        target=torch.as_tensor(truth(s,row),device=memory.device,dtype=torch.float32)
        prediction,_=predict(features(s,row,names,memory,projection),head)
        loss=F.smooth_l1_loss(prediction,target,beta=.02)
        normal,=torch.autograd.grad(fm,memory,retain_graph=True)
        auxiliary,*via_video=torch.autograd.grad(loss,[memory,*params],allow_unused=True)
        assert_current(auxiliary)
        norm=float(auxiliary.float().norm()); v_norm=sum(float(v.float().square().sum()) for v in via_video if v is not None)**.5
        ratio=float(normal.float().norm())/norm
        assert np.isfinite([ratio,norm,v_norm]).all() and min(ratio,norm,v_norm)>0
        gradients.append(dict(window=row['window'],moves=row['moves'],auxiliary_norm=norm,video_lora_norm=v_norm,
                              action_to_aux_ratio=ratio,direct_future_zero=True))
    assert fingerprint(rt.model)==initial and rt.teacher is None
    weights=out/'frozen_readout.json';write(weights,dict(names=names,weights=[v.tolist() for v in raw],only_clean_train_fit=True))
    write(out/'completed.json',dict(job=os.environ['SLURM_JOB_ID'],node=device['NodeList'],plan=plan['identity_sha256'],
           utc=now(),validation_windows=len(val),max_prediction_delta=float(delta.max()),gradients=gradients,
           calibration=.15*median(r['action_to_aux_ratio'] for r in gradients),frozen_readout=str(weights),
           frozen_readout_sha256=sha(weights),weights_unchanged=True,training_updates=0,rollouts=0))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('mode',choices=('tests','freeze','run'))
    mode=cli.parse_args().mode
    if mode=='tests':print(tests(),flush=True)
    elif mode=='freeze':freeze()
    else:run()
