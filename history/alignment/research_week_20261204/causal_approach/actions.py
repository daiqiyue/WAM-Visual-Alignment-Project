"""Validate the existing controller at every selected clean replan window."""
import csv
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch
from v150_clean_demo_physics.range_h5 import RangeFile
from v315_raw_camera_probe_recovery.extract import teacher_grid
from v3.evaluate import Policy
from v499_authorized_ice_evaluation.dispatch import live_allocation
from wrappers.models import CurrentObservation
from research_week_20261204.local_grasp_likelihood.run import Extractor,project
from research_week_20261204.local_grasp_likelihood.geometry import sample_grid,predict
from research_week_20261204.motion_direct.export import command
from .gate import HERE,read,sha,save_csv

W=HERE.parent
ALIGN=W.parent
METHODS=('native','state_only','dino','dino_shuffled')

@torch.no_grad()
def main(stage):
    src=HERE/('stage_'+stage);stage_proof=read(src/'completed.json')
    assert stage_proof['passes_timing'] and stage_proof['windows_sha256']==sha(src/'windows.json')
    lock=read(HERE/'actions_lock.json');assert all(sha(p)==h for p,h in lock['sources'].items())
    weights=read(W/'motion_direct/clean_motion_weights.json')
    names={t:n for n,t in weights['instruction_map'].items()}
    calib=read(ALIGN/'v142_projected_grasp/completed.json')['camera_calibration']
    local=read(W/'local_grasp_likelihood/GPU_7549991/clean_readout.json')
    plan=read(ALIGN/'v320_contact_lead_visual_probe/plan.json')['tasks']
    windows=read(src/'windows.json')
    dest=HERE/('GPU_'+live_allocation()['JobId']);dest.mkdir()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    results=[];bytes_read=0;unique=0
    with TemporaryDirectory() as tmp:
        ext=Extractor(Path(tmp)/'runtime');policy=Policy(ext.rt)
        for task in range(10):
            config=local[str(task)];points=np.asarray(config['points']);geo=calib[names[task]]['geometry']
            case_windows={}
            for w in windows:
                if w['task']==task:case_windows.setdefault((w['episode'],w['frame']),[]).append(w)
            with RangeFile(plan[str(task)]['url'],byte_limit=256*1024**2) as stream,h5py.File(stream,'r') as file:
                for (ep,f),uses in sorted(case_windows.items()):
                    w=uses[0];demo=file['data'][w['raw_demo']]
                    state=np.r_[demo['obs/ee_states'][f],demo['obs/gripper_states'][f]].astype(np.float32)
                    np.testing.assert_array_equal(state,w['pose'])
                    imgs=[np.ascontiguousarray(demo['obs/'+view][f][::-1,::-1]) for view in ('agentview_rgb','eye_in_hand_rgb')]
                    obs=CurrentObservation(*imgs,state,names[task])
                    policy.reset(); policy.calls=f//8
                    native=policy.action(obs,7); assert native.shape==(8,7) and np.isfinite(native).all()
                    teacher=(teacher_grid(ext.teacher,obs,ext.dino_proj)@ext.dino_out).reshape(2,14,14,32).cpu().numpy()
                    feats=[]
                    for i,cam in enumerate(('external','wrist')):
                        uv,mask=project(points,state,geo,cam)
                        feats.append(sample_grid(teacher[i],uv,mask))
                    descriptors=np.column_stack(feats)
                    commands={'native':native};clips={'native':0}
                    for method in METHODS[1:]:
                        pos=None if method=='state_only' else predict(descriptors,config['prior'],config[method])@points
                        commands[method],clips[method]=command(weights,method,task,state,native,pos)
                    expert=demo['actions'][f:f+4,:3];assert expert.shape==(4,3)
                    unique+=1
                    for use in uses:
                        for method,act in commands.items():
                            results.append(dict(task=task,episode=ep,frame=f,gate=use['method'],block=(f-use['trigger'])//8,
                               before_contact=use['before_contact'],method=method,clipped=clips[method],
                               error=float(np.abs(act[:4,:3]-expert).mean()),change=float(np.abs(act[:4,:3]-native[:4,:3]).mean())))
                bytes_read+=stream.downloaded
            print('scored',task,len(case_windows),flush=True)
        ext.verify()
    assert len(results)==len(windows)*4
    save_csv(dest/'windows.csv',results)
    means={};episodes=[]
    for gate in ('clock','observed'):
        means[gate]={}
        for m in METHODS:
            rr=[r for r in results if r['method']==m and r['gate']==gate]
            ids=sorted({r['episode'] for r in rr})
            vals=[]
            for ep in ids:
                sub=[r for r in rr if r['episode']==ep]
                v=np.mean([r['error'] for r in sub]);vals.append(v)
                episodes.append(dict(gate=gate,method=m,episode=ep,task=sub[0]['task'],windows=len(sub),mae=v))
            means[gate][m]=float(np.mean(vals))
    save_csv(dest/'episodes.csv',episodes)
    b=means['observed'];passed=b['dino']<min(b[m] for m in METHODS if m!='dino')
    proof=dict(action_means=means,passes_action=passed,unique_windows=unique,read_bytes=bytes_read,
               input=sha(src/'windows.json'),sources=sha(HERE/'actions_lock.json'),rows_sha256=sha(dest/'windows.csv'),
               episodes_sha256=sha(dest/'episodes.csv'),new_rollouts=0)
    (dest/'completed.json').write_text(json.dumps(proof,indent=2))
    print(proof,flush=True)
if __name__=='__main__':main(sys.argv[1])
