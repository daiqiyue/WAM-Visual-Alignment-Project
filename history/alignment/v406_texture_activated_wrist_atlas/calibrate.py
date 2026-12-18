"""Fit activation using the unchanged clean training wrist observations only."""

import math
import os
from pathlib import Path

import numpy as np

from v33.common import allocation,digest,now,sha,write
from v403_wrist_foreground_protection import fit
from v404_dino_protected_atlas import core,study


BASE=Path(__file__).resolve().parent
MARGIN=math.ceil(256**2*.02)
METHOD=core.ARMS[1]


def run():
    import torch
    from wrappers.models import CurrentObservation

    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    p=study.checked()
    data,episodes,_,labels,scope=fit.scopes()
    chosen=sorted(scope['train']+scope['calibration'])
    assert len(chosen)==1353 and all(episodes[ep]['split']=='train' for ep,_ in chosen)
    files=(Path(__file__),BASE/'FIT_GPU.sbatch',study.PLAN,Path(p['readout']),fit.depth.geometry.CLEAN)
    locked=dict(utc=now(),frames=chosen,threshold_rule='maximum original clean train changed pixels plus 2 percent of image area',
                pixel_margin=MARGIN,model=p['readout'],plus_inputs=0,policy_updates=0,
                sources={**labels,**{str(f):sha(f) for f in files}})
    locked['identity_sha256']=digest(locked)
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    write(out/'plan.json',locked)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    candidates=core.AtlasCorrection(p['readout'])
    root=fit.depth.ROOT/'phase1/assets'/data['repo_id']
    result=[]
    dummy=np.zeros((256,256,3),dtype=np.uint8)
    for (ep,frame),image,pose in fit.atlas.samples(root,chosen):
        current=CurrentObservation(dummy,image,pose,episodes[ep]['instruction'])
        _,change,_=candidates.apply(current,(METHOD,))[METHOD]
        result.append(dict(episode=ep,frame=frame,changed=int(change.sum())))
        if len(result)%250==0:
            print('TEXTURE_ACTIVATION_CLEAN_FRAMES',len(result),flush=True)
    assert len(result)==len(chosen)
    maximum=max(r['changed'] for r in result)
    write(out/'completed.json',dict(plan=locked['identity_sha256'],training_max=maximum,cutoff=maximum+MARGIN,
                      original_clean_only=True,plus_inputs=0,policy_updates=0,rows=result))
    print('TEXTURE_ACTIVATION_CLEAN_CUTOFF',maximum,maximum+MARGIN,flush=True)


if __name__=='__main__':
    run()
