"""Cross the direction and size of two fitted updates at each actual visual token."""
import csv
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import h5py
import numpy as np
import torch
from .model import WristAdapter,slots,replay,target,align
from .train import fixture,read,sha,HERE,W,ALIGN,Extractor,CurrentObservation,RangeFile,save_csv,distance,as_commands,live_allocation

class Swap(torch.nn.Module):
    def __init__(self,direction,length):
        super().__init__()
        self.direction=direction;self.length=length

    def forward(self,mem):
        ids=slots(mem[0].device)
        original=torch.cat([m.index_select(1,ids) for m in mem],0).float()
        _,a=self.direction(mem);_,b=self.length(mem)
        av=a.float()-original;bv=b.float()-original
        magnitude=av.norm(dim=-1,keepdim=True)
        delta=av/magnitude.clamp_min(1e-12)*bv.norm(dim=-1,keepdim=True)
        replacement=(original+delta).to(a.dtype)
        return [m.index_copy(1,ids,r[None]) for m,r in zip(mem,replacement,strict=True)],replacement

@torch.no_grad()
def main():
    out=HERE/('residual_'+live_allocation()['JobId']);out.mkdir()
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    point=read(HERE/'training_endpoint.json');assert sha(point['path'])==point['weights']
    ck=torch.load(point['path'],map_location='cpu',weights_only=False)
    base={a:WristAdapter().cuda().eval().requires_grad_(False) for a in ('control','aligned')}
    for a,m in base.items():m.load_state_dict(ck['adapters'][a],strict=True)
    branches={(a,b):(base[a] if a==b else Swap(base[a],base[b])) for a in base for b in base}
    saved=HERE/('GPU_'+point['job']);vr=read(saved/'completed.json');assert sha(saved/'validation.csv')==vr['rows']
    with (saved/'validation.csv').open() as f:verify={(r['arm'],int(r['episode']),int(r['frame'])):r for r in csv.DictReader(f) if r['step']=='616'}
    schedule=read(W/'approach_motion_fit/clean_schedule.json')['windows']
    names={e['task_index']:e['instruction'] for e in read(ALIGN.parent/'dataset_split_v3.json')['episodes'] if e['split']=='train'}
    tasks=read(ALIGN/'v320_contact_lead_visual_probe/plan.json')['tasks']
    assets=read(W/'joint_action_selection/results/completed.json')['source'];rows=[]
    with TemporaryDirectory() as temp:
        ext=Extractor(Path(temp)/'runtime');rt=ext.rt
        for t in range(10):
            path,=[Path(k) for k in assets if k.endswith(f'/task_{t}.npz')];assert sha(path)==assets[str(path)]
            with np.load(path) as d:arch=dict(d)
            with RangeFile(tasks[str(t)]['url'],byte_limit=512*1024**2) as stream,h5py.File(stream,'r') as h:
                for j,w in enumerate(x for x in schedule if x['task']==t):
                    if w['split']!='validation':continue
                    ep,frame=w['episode'],w['frame']
                    assert not arch['train'][j] and (ep,frame)==(arch['episode'][j],arch['frame'][j])
                    demo=h['data'][w['raw_demo']]
                    rgb=[np.ascontiguousarray(demo['obs/'+k][frame][::-1,::-1]) for k in ('agentview_rgb','eye_in_hand_rgb')]
                    ob=CurrentObservation(*rgb,arch['pose'][j],names[t]);expert=arch['expert'][j]
                    record=dict(ob=ob,seed=7+frame//8,original=demo['actions'][frame:frame+8],expert=expert,native=arch['draws'][j,0])
                    mem,_,cache=fixture(rt,record);te=target(ext.teacher,ob)
                    orig=torch.cat([m.index_select(1,slots(m.device)) for m in mem],0).float()
                    for (direction,length),module in branches.items():
                        pred,field=replay(rt,mem,cache,module)
                        cmd=as_commands(pred[0,:,:7].float().cpu().numpy(),rt.adapter.stats)
                        joint=distance(cmd,expert);kl=float(align(field,te))
                        if direction==length:
                            old=verify[direction,ep,frame]
                            np.testing.assert_allclose(joint,float(old['joint']),atol=1e-10,rtol=0)
                            np.testing.assert_allclose(kl,float(old['true_teacher_kl']),atol=1e-5,rtol=1e-6)
                        rows.append(dict(task=t,episode=ep,frame=frame,direction=direction,length=length,joint=joint,teacher_kl=kl,
                            relative_residual=float((field.float()-orig).norm()/orig.norm()),grip_errors=int((cmd[:,6]!=expert[:,6]).sum())))
            print('verified task',t,flush=True)
        ext.verify()
    assert len(rows)==840 and len({r['episode'] for r in rows})==70
    save_csv(out/'windows.csv',rows);summary=[]
    for a,b in branches:
        group=[r for r in rows if r['direction']==a and r['length']==b]
        summary.append(dict(direction=a,length=b,**{k:np.mean([r[k] for r in group]) for k in ('joint','teacher_kl','relative_residual')},grip_errors=sum(r['grip_errors'] for r in group)))
    save_csv(out/'summary.csv',summary)
    (out/'completed.json').write_text(json.dumps(dict(verified_originals=420,total=840,windows=210,source=point['weights'],scores=sha(out/'windows.csv'),protocol=sha(HERE/'residual_protocol.md'),new_rollouts=0),indent=2))
if __name__=='__main__':main()
