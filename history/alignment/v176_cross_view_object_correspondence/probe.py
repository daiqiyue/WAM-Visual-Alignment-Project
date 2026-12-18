"""Test explicit foreground cross-view identity without editing the native memory."""

from collections import Counter
import os

import numpy as np

from v33.common import allocation,digest,now,sha,write

from .data import BASE,PLAN,read


MODELS=('geometry','native_cosine','native_fit','h17_fit','native_local_site_swap')


def normalize(x):
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    return x/np.maximum(norm,1e-8)


def fit_view(a,b,weight):
    a,b=normalize(a),normalize(b)
    u,s,vt=np.linalg.svd(a.T@(weight[:,None]*b),full_matrices=False)
    transform=u@vt
    assert np.isfinite(transform).all() and np.allclose(transform.T@transform,np.eye(len(transform)),atol=1e-10)
    return transform


def scores(a,b,transform):
    mapped=normalize(a)@transform
    return np.sum(mapped*normalize(b),axis=1)



def local_features(memory, centers, projection):
    import torch
    from torch.nn import functional as F

    assert memory.shape==(1,784,2048) and np.asarray(centers).shape==(2,2,2)
    xy=torch.as_tensor(centers,device=memory.device,dtype=torch.float32).transpose(0,1)
    xy=((xy+.5)*(14/256)-.5).clamp(0,13)
    index=torch.arange(14,device=memory.device,dtype=torch.float32)
    weights=(1-(xy.unsqueeze(-1)-index).abs()).clamp_min(0.)
    wx,wy=weights.unbind(dim=2)
    mixing=(wy.unsqueeze(-1)*wx.unsqueeze(-2)).reshape(2,2,196)
    current=memory.reshape(2,14,2,14,2048)[0].permute(1,0,2,3).reshape(2,196,2048).float()
    sampled=torch.bmm(mixing,current).transpose(0,1)
    return F.layer_norm(sampled,(2048,))@projection


def tests():
    rand=np.random.default_rng(176);a=rand.normal(size=(80,8));x=rand.normal(size=(8,8));q,_=np.linalg.qr(x);b=a@q
    actual=fit_view(a,b,np.ones(len(a))/len(a))
    assert np.allclose(actual,q,atol=1e-11)
    assert np.all(scores(a,b,actual)>1-1e-9) and np.all(scores(a,-b,actual)<-1+1e-9)
    import torch
    from v171_same_scene_object_motion.probe import local_features as previous

    gen=torch.Generator().manual_seed(176);memory=torch.randn((1,784,2048),generator=gen,requires_grad=True)
    projection=torch.randn((2048,8),generator=gen)/8**.5
    center=np.array([[[0,0],[255,255]],[[86,64],[190,131]]])
    current=local_features(memory,center,projection)
    assert torch.allclose(current,previous(memory,center,projection),rtol=1e-5,atol=1e-5)
    current.square().sum().backward(); grad=memory.grad.reshape(2,14,2,14,2048)
    assert bool(grad[0,:,0].any()) and bool(grad[0,:,1].any()) and not bool(grad[1].any())
    return True


def main():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v124_future_noise_medoid.screen import checked,restore
    from v128_clean_motion_prior.retrieval import pose
    from v137_event_waypoint.mine import fit as ridge
    from v157_clean_carried_regions.probe import assert_reader
    from v168_clean_object_motion_alignment.qualify import assert_current

    device=allocation();assert 'H100' in torch.cuda.get_device_name().upper() and tests()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=read(PLAN);assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['original_clean_only'] and all(sha(f)==h for f,h in p['sources'].items())
    job=os.environ['SLURM_JOB_ID'];out=BASE/f'GPU_{job}';out.mkdir()
    rt=restore(out/'runtime',checked());rt.model.eval();original=fingerprint(rt.model)
    projection=torch.randn((2048,64),generator=torch.Generator().manual_seed(17601)).cuda()/64**.5
    samples={}
    for split,rows in p['rows'].items():
        data=Windows(split);parts=[]
        with torch.no_grad():
            for j,r in enumerate(rows):
                w=r['window'];item=data.at(w);seed=176000+10000*w['episode_index']+w['frame'];obs=item['current']
                h,meta=rt.action_conditioning_pass(obs,seed)
                assert meta['camera_order']==['external','wrist'] and not meta['GT_future_in_condition']
                memory=rt.memories(h,obs)[0]
                if j==0:assert_reader(rt,item,seed,memory)
                xy=np.asarray(r['centers']); delta=(xy[1]-xy[0])/256.
                kin=np.r_[1.,pose(obs.proprio[None])[0]]
                g=np.outer(kin,delta[0]).ravel()
                features=[local_features(z,xy,projection).cpu().numpy() for z in (h[17],memory)]
                parts.append((g,delta[1],features[0][1]-features[0][0],features[1][1]-features[1][0]))
        print(split,len(parts),flush=True)
        g,w,h,n=(np.stack(v) for v in zip(*parts,strict=True));samples[split]=(g,w,h,n)
    tg,tw,th,tn=samples['train'];vg,vw,vh,vn=samples['validation']
    episodes=Counter(r['window']['episode_index'] for r in p['rows']['train'])
    weights=np.asarray([1/episodes[r['window']['episode_index']] for r in p['rows']['train']]);weights/=weights.sum()
    gt=ridge(np.r_[tg,-tg],np.r_[tw,-tw],vg)
    h_fit=fit_view(th[:,0],th[:,1],weights); n_fit=fit_view(tn[:,0],tn[:,1],weights)
    order=np.asarray([-1. if r['swap_wrist'] else 1. for r in p['rows']['validation']]); fit=scores(vn[:,0],vn[:,1],n_fit)
    # The held-out right-camera ordering is intentionally blinded to the scorer.
    metrics=dict(geometry=np.sum(normalize(gt)*normalize(vw),axis=1)*order,
                 native_cosine=scores(vn[:,0],vn[:,1],np.eye(vn.shape[-1]))*order,
                 native_fit=fit*order,h17_fit=scores(vh[:,0],vh[:,1],h_fit)*order,native_local_site_swap=-fit*order)
    # Check the candidate loss connects to the real action memory and video LoRA.
    data=Windows('train');r=p['rows']['train'][0];item=data.at(r['window']);torch.set_grad_enabled(True)
    rt.train_mode();h,meta=rt.action_conditioning_pass(item['current'],17600)
    assert not meta['GT_future_in_condition'];m=rt.memories(h,item['current'])[0]
    q=local_features(m,r['centers'],projection);d=torch.nn.functional.normalize(q[1]-q[0],dim=1)
    fixed=torch.as_tensor(n_fit,device=d.device,dtype=d.dtype)
    auxiliary=torch.nn.functional.softplus(-4.*((d[0]@fixed)*d[1]).sum())
    params=[x for x in rt.e.transformer.parameters() if x.requires_grad]
    local,*through=torch.autograd.grad(auxiliary,[m,*params],allow_unused=True);assert_current(local)
    true_norm=sum(float(z.float().square().sum()) for z in through if z is not None)**.5
    assert true_norm>0 and fingerprint(rt.model)==original and rt.teacher is None
    write(out/'completed.json',dict(utc=now(),job=job,node=device['NodeList'],plan=p['identity_sha256'],weights_unchanged=True,
               original_clean_only=True,policy_updates=0,new_rollouts=0,video_lora_grad=true_norm,direct_future_zero=True,
               scores={k:v.tolist() for k,v in metrics.items()},projection_seed=17601,transform=n_fit.tolist()))


if __name__=='__main__':main()
