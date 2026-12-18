"""Check clean-only relational loss on the fixed policy, without optimizer updates."""
import json
import math
import os
from pathlib import Path
from statistics import median

import numpy as np
import torch

from native_kv_alignment_followup.segments import checked as native_plan
from native_kv_alignment_followup.state_digest import digest_state
from native_kv_alignment_followup.training import restore,state
from native_kv_alignment_followup.update import CurrentTeacher
from teacher_mean_alignment.calibrate import checked
from teacher_mean_alignment.training_core import supervised_action
from research_week_20261204.parameter_gradient_pair import norm,cosine
from v499_authorized_ice_evaluation.dispatch import live_allocation
from v6.data import Windows
from v67_arps.utils import fingerprint
from .measure import HERE,read,sha,save_csv
from .objective import RelationalAlignment


def main():
    alloc=live_allocation()
    assert 'H100' in torch.cuda.get_device_name()
    lock=read(HERE/'gpu_plan.json')
    assert all(sha(f)==d for f,d in lock['sources'].items())
    assert read(HERE/'CPU_7549204/completed.json')['passes']
    p=checked();assert len(p['samples'])==30
    prior=read(HERE.parent.parent/'teacher_mean_alignment/GPU_7294939/completed.json')
    out=HERE/('GPU_'+os.environ['SLURM_JOB_ID']);out.mkdir()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    runtime,opt=restore(out/'runtime',native_plan())
    assert fingerprint(runtime.model)==p['common_initialization']['fingerprint']
    teacher=CurrentTeacher()
    data=Windows('train')
    fixture=Windows('validation').get(0)['current']
    action_before=runtime.predict_action(fixture,81)
    before=digest_state(state(runtime,opt))
    native=runtime.model.action_model.native
    groups=dict(video=[v for v in runtime.e.transformer.parameters() if v.requires_grad],
                bridge=[v for v in runtime.model.action_model.bridge.parameters() if v.requires_grad],
                value=[v for n,v in native.named_parameters() if v.requires_grad and '.to_v.' in n],
                query=[v for n,v in native.named_parameters() if v.requires_grad and '.to_q.' in n])
    params=[v for g in groups.values() for v in g]
    assert len({id(v) for v in params})==len(params)==336
    metric=RelationalAlignment('cuda')
    rows=[]
    for spec,old in zip(p['samples'],prior['samples'],strict=True):
        assert spec==old['spec']
        runtime.train_mode()
        item=data.at(spec['window'])
        assert item['key']==spec['reference']['key'] and item['split']=='train'
        teacher_mean=teacher.current(item,data).mean(-2)
        action,_,pooled=supervised_action(runtime,item,spec['index'])
        assert float(action.detach())==old['action_FM']
        tf32=torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32=False
            losses,n=metric(pooled,teacher_mean,item['task_index'],item['episode_index'])
        finally:
            torch.backends.cuda.matmul.allow_tf32=tf32
        grads={'action':torch.autograd.grad(action,params,retain_graph=True,allow_unused=True)}
        for i,(name,v) in enumerate(losses.items()):
            grads[name]=torch.autograd.grad(v,params,retain_graph=i<len(losses)-1,allow_unused=True)
        offset=0
        for name,group in groups.items():
            sl=slice(offset,offset+len(group));offset=sl.stop
            gs={k:v[sl] for k,v in grads.items()};ns={k:norm(v) for k,v in gs.items()}
            assert ns['action']>0
            assert all((val==0 if name=='query' else val>0) for k,val in ns.items() if k!='action')
            row=dict(task=item['task_index'],episode=item['episode_index'],key=item['key'],stage=spec['stage'],group=name,anchors=n)
            for a in losses:
                row[a+'_loss']=float(losses[a].detach())
                row[a+'_norm']=ns[a]
                row[a+'_vs_action']=cosine(gs[a],gs['action'],ns[a],ns['action'])
                row[a+'_vs_bounded']=cosine(gs[a],gs['bounded_teacher'],ns[a],ns['bounded_teacher'])
            row['action_norm']=ns['action']
            assert all(math.isfinite(v) for v in row.values() if isinstance(v,float))
            rows.append(row)
        del grads,gs,action,pooled,losses,_
        if len(rows)%40==0:print('Clean windows checked:',len(rows)//4,flush=True)
    assert len(rows)==120 and all(v.grad is None for v in params) and digest_state(state(runtime,opt))==before
    assert np.array_equal(action_before,runtime.predict_action(fixture,81)) and digest_state(state(runtime,opt))==before
    save_csv(out/'gradients.csv',rows)
    summary={}
    for name in groups:
        sample=[r for r in rows if r['group']==name]
        summary[name]={k:median(r[k] for r in sample) if sample[0][k] is not None else None for k in sample[0] if k.endswith(('_norm','_vs_action','_vs_bounded','_loss'))}
    (out/'completed.json').write_text(json.dumps(dict(initialization=p['common_initialization']['fingerprint'],model_optimizer_rng_digest=before,
        case_count=30,group_rows=120,exact_action_and_resume_state=True,policy_updates=0,new_rollouts=0,allocation=alloc,
        locked=sha(HERE/'gpu_plan.json'),results_sha256=sha(out/'gradients.csv'),summary=summary),indent=2))
    print(summary)


if __name__=='__main__':main()
