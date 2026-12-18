"""Run the frozen policy once per clean frame and draw four joint actions."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import h5py
import numpy as np
import torch
from torch.nn import functional as F
from v150_clean_demo_physics.range_h5 import RangeFile
from v124_future_noise_medoid.consensus import normalized_actions
from v315_raw_camera_probe_recovery.extract import teacher_grid
from v499_authorized_ice_evaluation.dispatch import live_allocation
from wrappers.models import CurrentObservation
from research_week_20261204.local_grasp_likelihood.run import Extractor
from research_week_20261204.causal_approach.gate import read,sha
from .model import OFFSETS,expert_controls

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'approach_motion_fit'
ALIGN=HERE.parents[1]

def proposals(rt,obs,seed):
    hidden=rt.action_conditioning_pass(obs,seed)
    def cached(current,requested_seed,*args,**kwargs):
        assert current is obs and requested_seed in [seed+i for i in OFFSETS] and not args and not kwargs
        return hidden
    with patch.object(rt,'action_conditioning_pass',side_effect=cached):
        raw=np.stack([rt.predict_action(obs,seed+i) for i in OFFSETS])
    assert raw.shape==(4,8,7) and np.isfinite(raw).all()
    return raw,normalized_actions(raw,rt.adapter.stats)

def appearance(ext,obs):
    grid=(teacher_grid(ext.teacher,obs,ext.dino_proj)@ext.dino_out).reshape(2,14,14,32)
    return F.adaptive_avg_pool2d(grid.permute(0,3,1,2),(3,3)).reshape(-1).cpu().numpy()

@torch.no_grad()
def main(shard):
    job=live_allocation()['JobId']
    out=HERE/('GPU_'+job);out.mkdir()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    schedule=read(PREV/'clean_schedule.json')['windows']
    prev=read(PREV/'results/completed.json')['inputs']
    names={e['task_index']:e['instruction'] for e in read(ALIGN.parent/'dataset_split_v3.json')['episodes'] if e['split']=='train'}
    tasks=read(ALIGN/'v320_contact_lead_visual_probe/plan.json')['tasks']
    with TemporaryDirectory() as temp:
        ext=Extractor(Path(temp)/'runtime');rt=ext.rt
        assert not rt.adapter.stats['mask'][6]
        for t in range(5*shard,5*shard+5):
            windows=[w for w in schedule if w['task']==t]
            prior=PREV/('GPU_'+prev[t]['job'])/f'task_{t}.json'
            assert sha(prior)==prev[t]['sha256']
            old={(r['episode'],r['frame']):r for r in read(prior)}
            output={k:[] for k in ('pose','draws','visual','expert','episode','frame','block','train')}
            with RangeFile(tasks[str(t)]['url'],byte_limit=512*1024**2) as stream,h5py.File(stream,'r') as h5:
                for i,w in enumerate(windows):
                    ep,f=w['episode'],w['frame'];seed=7+f//8
                    demo=h5['data'][w['raw_demo']]
                    pose=np.r_[demo['obs/ee_states'][f],demo['obs/gripper_states'][f]].astype(np.float32)
                    np.testing.assert_array_equal(pose,w['pose'])
                    images=[np.ascontiguousarray(demo['obs/'+v][f][::-1,::-1]) for v in ('agentview_rgb','eye_in_hand_rgb')]
                    obs=CurrentObservation(*images,pose,names[t])
                    rt.reference_cache.clear() if hasattr(rt,'reference_cache') else None
                    raw,draws=proposals(rt,obs,seed)
                    np.testing.assert_array_equal(raw[0,:4,:3].flatten(),old[ep,f]['native'])
                    if i==0 or w['split']=='validation':
                        np.testing.assert_array_equal(raw[0],rt.predict_action(obs,seed))
                    expert=demo['actions'][f:f+8]
                    np.testing.assert_array_equal(expert[:4,:3].flatten(),old[ep,f]['expert'])
                    for k,value in dict(pose=pose,draws=draws,visual=appearance(ext,obs),expert=expert_controls(expert,rt.adapter.stats),
                                        episode=ep,frame=f,block=w['block'],train=w['split']=='train').items():
                        output[k].append(value)
            path=out/f'task_{t}.npz'
            np.savez_compressed(path,**{k:np.asarray(v) for k,v in output.items()})
            ext.verify()
            proof=dict(job=job,task=t,rows=len(windows),native_first4_verified=len(windows),
                       full_packet_verified=sum(i==0 or w['split']=='validation' for i,w in enumerate(windows)),
                       source_sha=sha(PREV/'clean_schedule.json'),code=sha(__file__),model_code=sha(HERE/'model.py'),
                       read_bytes=stream.downloaded,sha256=sha(path),protocol=sha(HERE/'protocol.md'))
            (out/f'receipt_{t}.json').write_text(json.dumps(proof,indent=2))
            print('verified',t,len(windows),flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
