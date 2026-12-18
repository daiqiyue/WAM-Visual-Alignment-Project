"""Frozen current-video readout on pose-matched motion-onset pairs."""

import os

import numpy as np
from scipy.spatial.transform import Rotation

from v33.common import allocation,digest,now,sha,write
from v171_same_scene_object_motion.probe import local_features,pair_readout

from .mine import BASE,PLAN,read


NAMES=('geometry','geometry_current_h17','geometry_current_reader','reader_visual_only','reader_site_swap')


def main():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v124_future_noise_medoid.screen import checked,restore
    from v128_clean_motion_prior.retrieval import pose
    from v157_clean_carried_regions.probe import assert_reader

    gpu=allocation();assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    window_plan=read(PLAN)
    assert window_plan['original_clean_only'] and all(sha(path)==expected for path,expected in window_plan['sources'].items())
    assert window_plan['identity_sha256']==digest({k:v for k,v in window_plan.items() if k!='identity_sha256'})
    job=os.environ['SLURM_JOB_ID'];out=BASE/f'GPU_{job}';out.mkdir()
    rt=restore(out/'runtime',checked());rt.model.eval();before=fingerprint(rt.model)
    z=torch.randn((2048,32),generator=torch.Generator().manual_seed(16600)).cuda()/32**.5
    arms={}
    for bucket,rows in window_plan['rows'].items():
        ds=Windows(bucket); feature_rows=[]; observed=set()
        with torch.no_grad():
            for pair in rows:
                sides=[]
                for key in ('first','second'):
                    rec=pair[key];w=rec['window']; t,ep=w['frame'],w['episode_index']; assert (ep,t) not in observed
                    item=ds.at(w); state=item['current'].proprio
                    assert np.array_equal(state,np.asarray(rec['pose'],dtype=np.float32))
                    seed=166000+10000*ep+t
                    h,meta=rt.action_conditioning_pass(item['current'],seed)
                    assert not meta['GT_future_in_condition'] and meta['camera_order']==['external','wrist']
                    memory=rt.memories(h,item['current'])[0]
                    if not observed:assert_reader(rt,item,seed,memory)
                    observed.add((ep,t))
                    centers=np.asarray(rec['centers']); rotation=Rotation.from_rotvec(state[3:6]).inv()
                    delta=rotation.apply(np.asarray(rec['object_xyz'])-state[:3])
                    descriptor=np.r_[pose(state[None])[0],delta,np.linalg.norm(delta),rotation.apply(rec['recent_eef']),
                                     centers.ravel()/256,rec['phase']]
                    def at(x):
                        return local_features(x,np.stack((centers,centers)),z)[0].cpu().numpy().ravel()
                    sides.append((descriptor,at(h[17]),at(memory)))
                g,h17,reader=(b-a for a,b in zip(*sides,strict=True))
                feature_rows.append((g,np.r_[g,h17],np.r_[g,reader],reader,np.r_[g,-reader]))
        print(bucket,len(rows),flush=True)
        arms[bucket]=dict(zip(NAMES,(np.stack(v) for v in zip(*feature_rows,strict=True)),strict=True))
    target=np.array([r['second_onset'] for r in window_plan['rows']['train']],dtype=float)
    x,y=arms['train'],arms['validation'];prediction={}
    for name in NAMES:
        prediction[name]=pair_readout(x['geometry_current_reader' if name=='reader_site_swap' else name],target,y[name]).tolist()
    assert rt.teacher is None and fingerprint(rt.model)==before
    write(out/'completed.json',dict(job=job,utc=now(),node=gpu['NodeList'],plan=window_plan['identity_sha256'],probabilities=prediction,
      weights_unchanged=True,policy_updates=0,new_rollouts=0,original_clean_only=True))


if __name__=='__main__':main()
