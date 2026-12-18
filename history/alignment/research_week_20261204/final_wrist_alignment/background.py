import os
import json
import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F
from research_week_20261204.denoising_visual_memory import run as base
from research_week_20261204.joint_action_selection.model import distance
from .model import slots,WristAdapter,sample,replay,target,align
from .review import sha,read,save,HERE

OUT=HERE/('snapshot_'+os.environ.get('SLURM_JOB_ID','unset'))
ARMS=('native','control','aligned','shuffled')

def measurements(ext,ob,seed,models,reference,verify_route):
    rt=ext.rt;mem=base.memory(rt,ob,seed)
    raw,c=sample(rt,mem,ob,seed,want_capture=True)
    natural=torch.cat([m.index_select(1,slots(m.device)) for m in mem],0)
    teacher=target(ext.teacher,ob)
    values={}
    for arm in ARMS:
        pred,field=(raw,natural) if arm=='native' else replay(rt,mem,c,models[arm])
        if arm!='native' and verify_route:
            final,ready=sample(rt,mem,ob,seed,models[arm],want_capture=True)
            for name in ('x','hidden','time'):
                torch.testing.assert_close(ready[name],c[name],rtol=0,atol=0)
            torch.testing.assert_close(pred,final,rtol=0,atol=0)
            modified,_=models[arm](mem)
            keep=torch.ones(784,dtype=torch.bool,device=mem[0].device)
            keep[slots(keep.device)]=False
            assert int(keep.sum())==588
            for before,after in zip(mem,modified,strict=True):
                torch.testing.assert_close(after[:,keep],before[:,keep],rtol=0,atol=0)
        cmd=base.as_commands(pred[0,:,:7].float().cpu().numpy(),rt.adapter.stats)
        if arm=='native':np.testing.assert_array_equal(cmd,reference)
        x=field.float();centered=x-x.mean(1,keepdim=True)
        values[arm]=(cmd,F.normalize(centered,dim=-1),dict(wrist_spatial_rms=float(centered.square().mean().sqrt()),
            relative_residual=float((x-natural.float()).norm()/natural.float().norm()),teacher_kl=float(align(field,teacher))))
    return values

@torch.no_grad()
def run(temp,job):
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    proof=read(HERE/'training_endpoint.json');assert proof['job']==job and sha(Path(proof['path']))==proof['weights']
    state=torch.load(proof['path'],map_location='cpu',weights_only=False)
    models={a:WristAdapter().cuda().eval().requires_grad_(False) for a in ARMS if a!='native'}
    for a,m in models.items():m.load_state_dict(state['adapters'][a],strict=True)
    _,_,proto,_=base.transfer.render_and_score.inputs(base.transfer.SNAPSHOT_JOB)
    cases={};original={}
    for suite in ('clean','plus'):
        r=read(base.PREVIOUS/(suite+'_receipt.json'));f=base.PREVIOUS/(suite+'_measurements.npz')
        assert sha(f)==r['sha256'];cases[suite]={c['case']:c for c in r['items']}
        with np.load(f) as data:original.update({c['case']:v[0] for c,v in zip(r['items'],data['draws'],strict=True)})
    rows=[]
    with TemporaryDirectory() as tmp,patch.object(base,'OUT',OUT):
        ext=base.Extractor(Path(tmp)/'runtime')
        for parent,cr in cases['clean'].items():
            co=base.measured_obs(cr,'clean',temp,proto);cv=measurements(ext,co,cr['seed'],models,original[parent],True)
            for case,r in cases['plus'].items():
                if r['parent']!=parent:continue
                assert all(cr[k]==r[k] for k in ('seed','pose','physics','task','frame'))
                ob=base.measured_obs(r,'plus',temp,proto);np.testing.assert_array_equal(co.proprio,ob.proprio)
                assert co.instruction==ob.instruction
                bv=measurements(ext,ob,r['seed'],models,original[case],True)
                for arm in ARMS:
                    clean,cf,cs=cv[arm];bg,bf,bs=bv[arm]
                    rows.append(dict(case=case,parent=parent,task=r['task'],arm=arm,joint=distance(bg,clean),
                        background_to_native_clean=distance(bg,original[parent]),clean_drift=distance(clean,original[parent]),
                        grip_disagreements=int((bg[:,6]!=clean[:,6]).sum()),wrist_cosine=float((cf*bf).sum(-1).mean()),
                        **{'clean_'+k:v for k,v in cs.items()},**{'plus_'+k:v for k,v in bs.items()}))
                del bv
            print('registered',parent,flush=True)
        ext.verify()
    assert len(rows)==160
    save(OUT/'registered.csv',rows);summary=[]
    fields=('joint','background_to_native_clean','clean_drift','wrist_cosine','clean_teacher_kl','plus_teacher_kl','clean_wrist_spatial_rms','plus_wrist_spatial_rms','plus_relative_residual')
    for arm in ARMS:
        rr=[r for r in rows if r['arm']==arm]
        summary.append(dict(arm=arm,**{k:np.mean([r[k] for r in rr]) for k in fields},grip=sum(r['grip_disagreements'] for r in rr)))
    save(OUT/'summary.csv',summary)
    task_ci=[]
    for ref in ('native','control','shuffled'):
        for k in ('joint','wrist_cosine','plus_teacher_kl'):
            by_task=np.array([np.mean([r[k] for r in rows if r['arm']=='aligned' and r['task']==t])-np.mean([r[k] for r in rows if r['arm']==ref and r['task']==t]) for t in range(10)])
            low,high=np.quantile(np.random.default_rng(630).choice(by_task,(20000,10)).mean(1),[.025,.975])
            task_ci.append(dict(reference=ref,metric=k,difference=by_task.mean(),low=low,high=high))
    save(OUT/'paired.csv',task_ci)
    (OUT/'completed.json').write_text(json.dumps(dict(pairs=40,physical_states=20,arms=4,protocol=sha(HERE/'background_protocol.md'),checkpoint=proof['weights'],scores=sha(OUT/'registered.csv'),new_rollouts=0),indent=2))
if __name__=='__main__':
    stage=sys.argv[1];temp=Path(sys.argv[2])
    if stage=='measure':run(temp,sys.argv[3])
    else:
        OUT.mkdir(exist_ok=True)
        # The reused renderer writes each suite under BASE/GPU_<allocation>.
        with patch.object(base,'HERE',HERE),patch.object(base,'OUT',HERE/('GPU_'+os.environ['SLURM_JOB_ID'])):
            base.render(stage,temp)
        src=HERE/('GPU_'+os.environ['SLURM_JOB_ID'])/stage
        (OUT/stage).symlink_to(src)
