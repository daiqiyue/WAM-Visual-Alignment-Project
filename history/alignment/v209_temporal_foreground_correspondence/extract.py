"""Read motion-correspondence descriptors from both clean frames without policy changes."""

import os

import numpy as np

from v33.common import allocation,digest,now,sha,write
from v124_future_noise_medoid import screen
from v204_local_foreground_alignment.extract import grids

from .data import BASE,DIM,SEED,SHIFT,checked,read


def pool(grid,membership):
    import torch
    import torch.nn.functional as F

    index,mass=membership
    weight=torch.as_tensor(mass,device=grid.device,dtype=torch.float32)
    out=(grid[index]*weight[:,None]).sum(dim=0)/weight.sum()
    return F.normalize(out,dim=0)


def run():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v157_clean_carried_regions.probe import assert_reader

    node=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p=checked()
    phase=('train','validation')[int(os.environ['SLURM_ARRAY_TASK_ID'])]
    job=os.environ['SLURM_JOB_ID']
    out=BASE/f'GPU_{job}_{phase}';out.mkdir()
    agent=screen.restore(out/'runtime',screen.checked())
    point=p['policy_checkpoint']
    assert load(point['receipt'],agent,read(p['policy_plan']))['step']==10000
    manual=fingerprint(agent.model)
    assert manual==point['fingerprint'] and agent.teacher is None
    agent.model.eval()
    ds=Windows(phase)
    projection=torch.randn((2048,DIM),generator=torch.Generator().manual_seed(SEED)).cuda()/DIM**.5
    rows=p['records'][phase]
    cache={}
    raw=[]; shifted=[]; proprio=[]
    with torch.no_grad():
        for i,row in enumerate(rows):
            w=row['window']; ep=w['episode_index']; cam=row['camera']
            encoded=[]
            for t in (w['frame'],row['end']):
                key=ep,t
                if key not in cache:
                    item=ds.at(dict(w,frame=t));obs=item['current']
                    noise=209000+2000*ep+t
                    hidden,meta=agent.action_conditioning_pass(obs,noise)
                    assert meta['camera_order']==['external','wrist'] and not meta['GT_future_in_condition']
                    view=agent.memories(hidden,obs)[0]
                    if not cache:
                        assert_reader(agent,item,noise,view)
                    cache[key]=(grids(view,projection).cpu(),obs.proprio.copy())
                encoded.append(cache[key])
            (a,pa),(b,pb)=encoded
            a,b=a[cam],b[cam]
            zero=torch.zeros(DIM)
            raw.append(torch.stack([pool(a,row['anchor']),pool(b,row['positive']),pool(b,row['vacated']),
                                    pool(b,row['other']) if row['other'] else zero]).numpy())
            wrong=a.reshape(14,14,DIM).roll(SHIFT,dims=(0,1)).reshape(196,DIM)
            shifted.append(pool(wrong,row['anchor']).numpy())
            proprio.append(np.stack([pa,pb]))
            if (i+1)%100==0:
                print('TEMPORAL_PAIRS_READ',phase,i+1,flush=True)
    assert fingerprint(agent.model)==manual
    evidence=out/'descriptors.npz'
    np.savez_compressed(evidence,raw=np.asarray(raw),misregistered=np.asarray(shifted),proprio=np.asarray(proprio))
    write(out/'completed.json',dict(utc=now(),job=job,node=node['NodeList'],plan=p['identity_sha256'],
              split=phase,rows=digest(rows),encoded_original_frames=len(cache),data=str(evidence),sha256=sha(evidence),
              exact_native_policy=True, original_clean_only=True,no_training_updates=True,new_rollouts=0))


if __name__=='__main__':
    run()
