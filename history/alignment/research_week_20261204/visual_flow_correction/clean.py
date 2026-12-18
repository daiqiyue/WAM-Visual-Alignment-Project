import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch
from research_week_20261204.joint_action_selection.extract import read,sha, Extractor, RangeFile, CurrentObservation, ALIGN
from research_week_20261204.joint_action_selection.model import distance
from research_week_20261204.causal_approach.gate import save_csv
from research_week_20261204.denoising_visual_memory.run import as_commands
from v499_authorized_ice_evaluation.dispatch import live_allocation
from .sampling import flow,infer,body

HERE=Path(__file__).resolve().parent
JOINT=HERE.parent/'joint_action_selection'
SCHEDULE=HERE.parent/'approach_motion_fit/clean_schedule.json'

@torch.no_grad()
def run(stage,shard):
    job=live_allocation()['JobId'];out=HERE/('GPU_'+job);out.mkdir()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    schedule=read(SCHEDULE)['windows'];old=read(JOINT/'results/completed.json')['source']
    names={e['task_index']:e['instruction'] for e in read(ALIGN.parent/'dataset_split_v3.json')['episodes'] if e['split']=='train'}
    tasks=read(ALIGN/'v320_contact_lead_visual_probe/plan.json')['tasks']
    if stage=='validate':
        wt=HERE/'fit/weights.npz';assert sha(wt)==read(HERE/'fit/completed.json')['weights']
        with np.load(wt) as data: weights=dict(data)
    summary=[];states=[]
    with TemporaryDirectory() as temp:
        e=Extractor(Path(temp)/'runtime');rt=e.rt
        for task in range(shard*5,shard*5+5):
            f,= [Path(k) for k in old if k.endswith(f'/task_{task}.npz')]
            assert sha(f)==old[str(f)]
            with np.load(f) as a: archived=dict(a)
            windows=[w for w in schedule if w['task']==task]
            assert len(windows)==len(archived['train'])
            with RangeFile(tasks[str(task)]['url'],byte_limit=512*1024**2) as stream,h5py.File(stream,'r') as h5:
                for j,w in enumerate(windows):
                    ep=int(w['episode']);frame=w['frame'];block=w['block'];seed=7+frame//8
                    train=w['split']=='train'
                    assert (ep,frame,block,train)==tuple(archived[k][j] for k in ('episode','frame','block','train'))
                    if stage=='validate' and train:continue
                    demo=h5['data'][w['raw_demo']]
                    pose=np.r_[demo['obs/ee_states'][frame],demo['obs/gripper_states'][frame]].astype(np.float32)
                    np.testing.assert_array_equal(pose,archived['pose'][j])
                    imgs=[np.ascontiguousarray(demo['obs/'+v][frame][::-1,::-1]) for v in ('agentview_rgb','eye_in_hand_rgb')]
                    obs=CurrentObservation(*imgs,pose,names[task])
                    feat,_=rt.action_conditioning_pass(obs,seed)
                    memories=rt.memories(feat,obs);del feat
                    raw,estimate=flow(rt,obs,seed,memories)
                    cmd=as_commands(raw,rt.adapter.stats)
                    np.testing.assert_array_equal(cmd,archived['draws'][j,0])
                    if stage=='extract':
                        states.append([task,ep,frame,block,int(train),*estimate.flatten().tolist(),*raw.flatten().tolist()])
                    else:
                        expert=archived['expert'][j]
                        for arm in ('native','body','dino','shuffled'):
                            if arm=='native':value=raw
                            else:
                                def change(x):
                                    np.testing.assert_array_equal(x,estimate)
                                    return infer(weights,arm,body(task,pose,block,x),archived['visual'][j])
                                value,_=flow(rt,obs,seed,memories,change)
                            chosen=as_commands(value,rt.adapter.stats)
                            delta=np.abs(chosen-expert)
                            summary.append(dict(task=task,episode=ep,frame=frame,block=block,arm=arm,joint=distance(chosen,expert),
                                translation=delta[:,:3].mean(),rotation=delta[:,3:6].mean(),gripper=delta[:,6].mean(),
                                cont_gripper=np.abs(value[:,6]-expert[:,6]).mean(),command_change=distance(chosen,cmd),
                                grip_flips=int((chosen[:,6]!=cmd[:,6]).sum())))
            print('verified',stage,task,flush=True)
        e.verify()
    path=out/('states.csv' if stage=='extract' else 'windows.csv')
    if stage=='extract':
        np.savetxt(path,np.array(states),delimiter=',',fmt='%.9g')
    else:save_csv(path,summary)
    (out/'completed.json').write_text(json.dumps(dict(stage=stage,shard=shard,rows=len(states or summary),file=sha(path),protocol=sha(HERE/'protocol.md'))))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
