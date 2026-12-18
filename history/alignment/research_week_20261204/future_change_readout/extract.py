"""Collect deployable native visual features and separate clean demonstration targets."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import av
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from wrappers.models import CurrentObservation
from research_week_20261204.causal_approach.gate import read,sha
from research_week_20261204.denoising_visual_memory.run import memory
from research_week_20261204.final_wrist_alignment.model import sample
from research_week_20261204.final_wrist_alignment.deploy import physical
from research_week_20261204.local_grasp_likelihood.run import Extractor,teacher_grid,live_allocation
from v124_future_noise_medoid.consensus import normalized_actions
from v66_arps.state import current_camera_tokens

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SPLIT=ROOT/'dataset_split_v3.json'

def compact(field,cameras):
    grid=field.reshape(cameras,14,14,32).permute(0,3,1,2)
    return F.adaptive_avg_pool2d(grid,(3,3)).reshape(-1)

def current(rt,ob,seed,projection):
    mem=memory(rt,ob,seed)
    raw,_=sample(rt,mem,ob,seed)
    actions=physical(raw[0,:,:7].float().cpu().numpy(),rt.adapter.stats)
    # Both time slots still go into every native action reader. Only the small add-on
    # reads this pooled T0 field, and the original eight commands are available to it.
    x=F.layer_norm(current_camera_tokens(mem[0]).float(),(2048,))@projection
    return compact(x,2).cpu().numpy(),actions

def teacher(ext,ob):
    grid=teacher_grid(ext.teacher,ob,ext.dino_proj)@ext.dino_out
    return compact(grid.reshape(2,196,32)[:1],1).cpu().numpy()

def frames(path):
    with av.open(str(path)) as source:
        return np.stack([f.to_ndarray(format='rgb24') for f in source.decode(video=0)])

@torch.no_grad()
def main(part):
    job=live_allocation()['JobId']
    out=HERE/('GPU_'+job)
    out.mkdir()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    split=read(SPLIT)
    base=ROOT/'phase1/assets'/split['repo_id']
    entries=sorted((e for e in split['episodes'] if e['split'] in ('train','validation')),key=lambda e:e['episode_index'])
    assert len(entries)==379
    bank={k:[] for k in ('episode','task','frame','length','train','pose','native','expert','input','delta')}
    sources={}
    checks=0
    with TemporaryDirectory() as tmp:
        ext=Extractor(Path(tmp)/'runtime')
        for ep in entries[part::5]:
            eid=ep['episode_index']
            filename=f'episode_{eid:06d}'
            data=base/'data/chunk-000'/(filename+'.parquet')
            paths=[base/'videos/chunk-000'/('observation.images.'+name)/(filename+'.mp4') for name in ('image','wrist_image')]
            tab=pq.read_table(data,columns=['action','observation.state','episode_index'])
            poses=np.stack(tab['observation.state'].to_pylist()).astype(np.float32)
            expert=np.stack(tab['action'].to_pylist())
            assert len(poses)==ep['length'] and set(tab['episode_index'].to_pylist())=={eid}
            assert expert.shape==(len(poses),7) and np.isin(expert[:,6],[0,1]).all()
            rgbs=[frames(p) for p in paths]
            assert all(len(v)==len(poses) for v in rgbs)
            for p in [data,*paths]:sources[str(p)]=sha(p)
            def obs(f):
                return CurrentObservation(rgbs[0][f],rgbs[1][f],poses[f],ep['instruction'])
            used=list(range(0,len(poses)-7,16))
            targets={f:teacher(ext,obs(f)) for f in sorted(set(used)|{min(f+16,len(poses)-1) for f in used})}
            for f in used:
                ob=obs(f);seed=7+f//8
                feat,actions=current(ext.rt,ob,seed,ext.memory_proj)
                if f==0:
                    np.testing.assert_array_equal(actions,ext.rt.predict_action(ob,seed))
                    checks+=1
                xp=normalized_actions(expert[f:f+8],ext.rt.adapter.stats)
                a=normalized_actions(actions,ext.rt.adapter.stats)
                assert a.shape==xp.shape==(8,7) and np.isin(a[:,6],[0,1]).all()
                values=dict(episode=eid,task=ep['task_index'],frame=f,length=len(poses),train=ep['split']=='train',
                            pose=poses[f],native=a.astype('float32'),expert=xp.astype('float32'),input=feat.astype('float16'),
                            delta=(targets[min(f+16,len(poses)-1)]-targets[f]).astype('float16'))
                for k,v in values.items():bank[k].append(v)
            print('clean windows',eid,len(used),flush=True)
        ext.verify()
    assert checks==len(entries[part::5])
    file=out/f'windows_{part}.npz'
    np.savez_compressed(file,**{k:np.asarray(v) for k,v in bank.items()})
    (out/'completed.json').write_text(json.dumps(dict(part=part,windows=len(bank['episode']),episodes=checks,source=sources,
        native_parity=checks,file=str(file),sha256=sha(file),code=sha(__file__),split=sha(SPLIT),protocol=sha(HERE/'protocol.md')),indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('part',type=int,choices=range(5));main(parser.parse_args().part)
