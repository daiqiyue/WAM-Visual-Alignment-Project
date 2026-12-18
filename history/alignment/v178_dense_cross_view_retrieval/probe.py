"""Search the complete wrist grid, given only a single external-camera query."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path

import numpy as np

from v33.common import allocation,digest,now,sha,write
from v176_cross_view_object_correspondence import probe as prior
from v176_cross_view_object_correspondence.data import PLAN as SOURCE,read


BASE=Path(__file__).resolve().parent
PLAN=BASE/'plan.json'
GRID=(np.stack(np.meshgrid(np.arange(14),np.arange(14)),axis=-1).reshape(-1,2)+.5)/14
MODES=('geometry','visual_raw','visual_fitted','geometry_and_visual')


def choose(geom,score):
    distances=((geom[:,None]-GRID[None])**2).sum(axis=-1)
    return GRID[np.argmax(4.*score-distances/(2*(2/14)**2),axis=1)]


def checks():
    n=GRID[80:81]; score=np.full((1,len(GRID)),-1.); score[0,80]=1.
    assert np.array_equal(choose(n,score),n)
    assert len(np.unique(GRID,axis=0))==196 and np.all((0<GRID)&(GRID<1))
    assert np.array_equal(choose(n,np.zeros_like(score)),n)
    return True


def freeze():
    from v166_clean_object_motion_readout.probe import slurm_done

    assert not PLAN.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    p=read(SOURCE); verdict=read(prior.BASE/'verified.json');slurm_done(verdict['job'])
    out=prior.BASE/f"GPU_{verdict['job']}"/'completed.json'
    assert p['original_clean_only'] and sha(out)==verdict['source_sha256'] and all(sha(f)==h for f,h in p['sources'].items())
    assert read(out)['plan']==p['identity_sha256'] and checks()
    files=(SOURCE,Path(__file__),BASE/'audit.py',Path(prior.__file__),out,prior.BASE/'verified.json')
    lock=dict(utc=now(),source=str(SOURCE),candidate_grid='all 196 native current wrist tokens; target centre excluded from val features',
              original_clean_only=True,projection_seed=17601,source_hashes={str(f):sha(f) for f in files},tests=checks())
    lock['identity_sha256']=digest(lock);write(PLAN,lock)


def readout_inputs(rt, data, row, projection, *, train, verify_reader=False):
    import torch
    from torch.nn.functional import layer_norm
    from v128_clean_motion_prior.retrieval import pose

    w=row['window'];item=data.at(w);obs=item['current']; seed=176000+10000*w['episode_index']+w['frame']
    h,meta=rt.action_conditioning_pass(obs,seed)
    assert not meta['GT_future_in_condition'] and meta['camera_order']==['external','wrist']
    memory=rt.memories(h,obs)[0]; assert memory.shape==(1,784,2048)
    if verify_reader:
        from v157_clean_carried_regions.probe import assert_reader
        assert_reader(rt,item,seed,memory)
    centers=np.asarray(row['centers']).copy()
    if not train:
        # The query location is in the external image. Wrist location is not
        # permitted as part of the fitted or raw search inputs at validation.
        centers[:,1,:]=0
    sample=prior.local_features(memory,centers,projection).cpu().numpy()
    all_locations=memory.reshape(2,14,2,14,2048)[0].permute(1,0,2,3).reshape(2,196,2048).float()
    grid=(layer_norm(all_locations,(2048,))@projection).cpu().numpy();avg=grid.mean(axis=1)
    state=np.r_[1.,pose(obs.proprio[None])[0],np.eye(10)[w['task_index']]]
    xy=(centers[:,0]+.5)/256.; geometry=np.stack([np.outer(state,np.r_[1.,here]).ravel() for here in xy])
    return geometry,sample[:,0]-avg[0],sample[:,1]-avg[1] if train else None,grid[1]-avg[1]


def run():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v124_future_noise_medoid.screen import checked,restore
    from v137_event_waypoint.mine import fit as ridge

    dev=allocation();assert 'H100' in torch.cuda.get_device_name().upper() and checks()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=read(PLAN);assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['original_clean_only'] and all(sha(f)==h for f,h in p['source_hashes'].items())
    lock=read(p['source']);job=os.environ['SLURM_JOB_ID'];out=BASE/f'GPU_{job}';out.mkdir()
    rt=restore(out/'runtime',checked());rt.model.eval(); before=fingerprint(rt.model)
    z=torch.randn((2048,64),generator=torch.Generator().manual_seed(p['projection_seed'])).cuda()/64**.5
    train=lock['rows']['train']; val=lock['rows']['validation']; ds=Windows('train');g=[];q=[];t=[];target=[]
    with torch.no_grad():
        for index,row in enumerate(train):
            a,b,c,_=readout_inputs(rt,ds,row,z,train=True,verify_reader=index==0)
            g.extend(a);q.extend(b);t.extend(c);target.extend((np.asarray(row['centers'])[:,1]+.5)/256.)
        episodes=Counter(r['window']['episode_index'] for r in train)
        weights=np.repeat([1./episodes[r['window']['episode_index']] for r in train],2);weights/=weights.sum()
        transform=prior.fit_view(np.stack(q),np.stack(t),weights)
        ds=Windows('validation');geom=[];queries=[];grids=[]
        for index,row in enumerate(val):
            a,b,c,grid=readout_inputs(rt,ds,row,z,train=False,verify_reader=index==0);assert c is None
            geom.extend(a);queries.extend(b);grids.extend([grid,grid])
    query=prior.normalize(np.stack(queries)); grids=np.stack(grids)
    grids=prior.normalize(grids.reshape(-1,grids.shape[-1])).reshape(grids.shape)
    raw=np.einsum('bc,bnc->bn',query,grids);appearance=np.einsum('bc,bnc->bn',query@transform,grids);xy=np.clip(ridge(np.stack(g),np.stack(target),np.stack(geom)),0.,1.)
    predictions=dict(geometry=xy,visual_raw=GRID[np.argmax(raw,axis=1)],visual_fitted=GRID[np.argmax(appearance,axis=1)],
                     geometry_and_visual=choose(xy,appearance));assert rt.teacher is None and fingerprint(rt.model)==before
    write(out/'completed.json',dict(utc=now(),job=job,node=dev['NodeList'],plan=p['identity_sha256'],original_clean_only=True,
        candidates_per_query=len(GRID),val_target_inputs=0,existing_action_memory_equal=True,policy_updates=0,new_rollouts=0,
        predictions={k:v.reshape(-1,2,2).tolist() for k,v in predictions.items()}))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--freeze',action='store_true');a=p.parse_args();freeze() if a.freeze else run()
