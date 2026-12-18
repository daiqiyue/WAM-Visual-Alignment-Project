"""Compute the final-step readout by time slot and camera at all eight native reader depths."""
import os
import sys
import csv
import json
from math import factorial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import torch
from research_week_20261204.denoising_visual_memory import run as previous
from research_week_20261204.joint_action_selection.model import distance
from v66_arps.state import current_camera_tokens

HERE=Path(__file__).resolve().parent
OUT=HERE/('GPU_'+os.environ.get('SLURM_JOB_ID','unset'))
ORIG=previous.HERE/'GPU_7552833'
GROUPS=('current_external','current_wrist','future_external','future_wrist')
METRICS=('joint','grip_binary','grip_cont','translation','rotation')

def masks():
    indices=torch.arange(784,device='cuda').reshape(2,14,2,14)
    groups=torch.zeros((4,784),device='cuda',dtype=torch.bool)
    for slot in range(2):
        for camera in range(2):
            groups[2*slot+camera,indices[slot,:,camera].reshape(-1)]=True
    assert (groups.sum(1)==196).all() and (groups.sum(0)==1).all()
    # Verify absolute ordered current-camera indices against the native training helper.
    native=current_camera_tokens(indices.reshape(1,784,1))[0,:,:,0]
    for camera in range(2):torch.testing.assert_close(indices[0,:,camera].reshape(-1),native[camera])
    return [groups[[k for k in range(4) if m&(1<<k)]].any(0)[None,:,None] for m in range(16)]

def main(suite,temp):
    if suite!='measure':
        with patch.object(previous,'OUT',OUT),patch.object(previous,'HERE',HERE):previous.render(suite,temp)
        return
    with patch.object(previous,'OUT',OUT),torch.no_grad():
        compute(temp)

def compute(temp):
    read,sha=previous.read,previous.sha
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    receipt=read(ORIG/'completed.json')
    assert sha(ORIG/'gripper.csv')==receipt['grips'] and sha(ORIG/'paired_scores.csv')==receipt['scores']
    with (ORIG/'gripper.csv').open() as f: rawmap={(r['case'],int(r['mask']),int(r['step'])):float(r['grip_raw']) for r in csv.DictReader(f)}
    with (ORIG/'paired_scores.csv').open() as f: oldrows={(r['case'],int(r['mask'])):r for r in csv.DictReader(f)}
    _,_,proto,_=previous.transfer.render_and_score.inputs(previous.transfer.SNAPSHOT_JOB)
    cases={};archive={}
    for s in ('clean','plus'):
        rec=read(previous.PREVIOUS/(s+'_receipt.json'))
        file=previous.PREVIOUS/(s+'_measurements.npz');assert sha(file)==rec['sha256']
        cases[s]={r['case']:r for r in rec['items']}
        with np.load(file) as a:archive.update({r['case']:x[0] for r,x in zip(rec['items'],a['draws'],strict=True)})
    rows=[];groups=masks()
    with TemporaryDirectory() as folder:
        ext=previous.Extractor(Path(folder)/'runtime');rt=ext.rt
        for parent,c in cases['clean'].items():
            co=previous.measured_obs(c,'clean',temp,proto)
            clean=previous.memory(rt,co,c['seed'])
            for cid,r in cases['plus'].items():
                if r['parent']!=parent:continue
                assert all(c[k]==r[k] for k in ('physics','pose','seed','frame','task'))
                ob=previous.measured_obs(r,'plus',temp,proto)
                np.testing.assert_array_equal(co.proprio,ob.proprio)
                bg=previous.memory(rt,ob,c['seed']);target=archive[parent]
                grip=np.array([rawmap[cid,15,i] for i in range(8)],dtype=np.float32)
                for m,selector in enumerate(groups):
                    hybrid=[torch.where(selector,x,y) for x,y in zip(clean,bg,strict=True)]
                    raw=previous.routed_sample(rt,hybrid,bg,ob,c['seed'],8)
                    out=previous.as_commands(raw,rt.adapter.stats)
                    diff=np.abs(out-target)
                    result=dict(case=cid,parent=parent,task=c['task'],mask=m,joint=float(distance(out,target)),
                            grip_binary=diff[:,6].mean(),grip_cont=np.abs(raw[:,6]-grip).mean(),
                            translation=diff[:,:3].mean(),rotation=diff[:,3:6].mean())
                    if m in (0,15):
                        om=0 if m==0 else 8
                        np.testing.assert_array_equal(raw[:,6],[rawmap[cid,om,i] for i in range(8)])
                        for metric in METRICS:np.testing.assert_allclose(result[metric],float(oldrows[cid,om][metric]),rtol=1e-6,atol=1e-8)
                        if m==0:np.testing.assert_array_equal(out,archive[cid])
                    rows.append(result)
            print('verified',parent,flush=True)
        ext.verify()
    assert len(rows)==640
    previous.save_csv(OUT/'paired_scores.csv',rows)
    results=[];summary=[]
    for k in METRICS:
        tab={cid:{r['mask']:r[k] for r in rows if r['case']==cid} for cid in cases['plus']}
        means=np.mean([[t[i] for i in range(16)] for t in tab.values()],axis=0)
        summary.extend(dict(metric=k,mask=i,error=n) for i,n in enumerate(means))
        contributions=[]
        for i,name in enumerate(GROUPS):
            vals=np.array([sum(factorial(m.bit_count())*factorial(3-m.bit_count())/24*(t[m]-t[m|(1<<i)]) for m in range(16) if not m&(1<<i)) for t in tab.values()])
            contributions.append(vals.mean())
            results.append(dict(metric=k,group=name,contribution=vals.mean(),fraction=vals.mean()/(means[0]-means[15]),single_error=means[1<<i],
                                omit_error=means[15^(1<<i)],positive=int((vals>1e-9).sum()),negative=int((vals< -1e-9).sum())))
        np.testing.assert_allclose(sum(contributions),means[0]-means[15],atol=1e-7)
    previous.save_csv(OUT/'contributions.csv',results);previous.save_csv(OUT/'subset_summary.csv',summary)
    (OUT/'completed.json').write_text(json.dumps(dict(pairs=40,starts=20,conditions=16,verified_endpoints=80,new_rollouts=0,training_updates=0,
        score_hash=sha(OUT/'paired_scores.csv'),protocol=sha(HERE/'protocol.md')),indent=2))
if __name__=='__main__':main(sys.argv[1],Path(sys.argv[2]))
