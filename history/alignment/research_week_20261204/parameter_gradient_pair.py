"""No-update paired gradients on the thirty pre-existing clean calibration windows."""
import json
import math
import os
from pathlib import Path
from statistics import median

import numpy as np
import torch

from native_kv_alignment_followup.segments import checked as native_plan
from native_kv_alignment_followup.state_digest import digest_state
from native_kv_alignment_followup.training import restore, state
from native_kv_alignment_followup.update import CurrentTeacher
from teacher_mean_alignment.calibrate import checked
from teacher_mean_alignment.objective import FrozenMeanReadout
from teacher_mean_alignment.training_core import supervised_action
from v499_authorized_ice_evaluation.dispatch import live_allocation
from v6.data import Windows
from v67_arps.utils import fingerprint
from .case_exposure import HERE, read, sha


def norm(grads):
    terms=[g.float().square().sum() for g in grads if g is not None]
    return float(torch.stack(terms).sum().sqrt()) if terms else 0.


def cosine(left,right,a,b):
    if a==0 or b==0:
        return None
    terms=[(g.float()*h.float()).sum() for g,h in zip(left,right,strict=True)
           if g is not None and h is not None]
    return float(torch.stack(terms).sum())/(a*b) if terms else 0.


def main():
    allocation=live_allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p=checked()
    lock=read(HERE/'parameter_gradient_plan.json')
    assert all(sha(path)==value for path,value in lock['sources'].items())
    assert lock['calibration_plan']==p['identity_sha256']
    prior=read(lock['previous_teacher_gradient_receipt'])
    assert prior['plan']==p['identity_sha256'] and len(p['samples'])==30
    out=HERE/('parameter_gradient_GPU_'+os.environ['SLURM_JOB_ID'])
    out.mkdir()
    runtime,opt=restore(out/'runtime',native_plan())
    assert fingerprint(runtime.model)==p['common_initialization']['fingerprint']
    targeter=FrozenMeanReadout(p['readout'],'cuda')
    teacher=CurrentTeacher()
    data=Windows('train')
    fixture=Windows('validation').get(0)['current']
    physical=runtime.predict_action(fixture,81)
    before=digest_state(state(runtime,opt))
    native=runtime.model.action_model.native
    groups=dict(video=[v for v in runtime.e.transformer.parameters() if v.requires_grad],
                bridge=[v for v in runtime.model.action_model.bridge.parameters() if v.requires_grad],
                value_LoRA=[v for name,v in native.named_parameters() if v.requires_grad and '.to_v.' in name],
                query_LoRA=[v for name,v in native.named_parameters() if v.requires_grad and '.to_q.' in name])
    params=[v for group in groups.values() for v in group]
    assert len({id(v) for v in params})==len(params)==336
    assert [sum(v.numel() for v in group) for group in groups.values()]==prior['trainable_group_counts']
    weight=prior['selected_global_mean_loss_weight']
    rows=[]
    with (out/'windows.jsonl').open('x',buffering=1) as stream:
        for spec,old in zip(p['samples'],prior['samples'],strict=True):
            assert spec==old['spec']
            runtime.train_mode()
            item=data.at(spec['window'])
            assert item['split']=='train' and item['key']==spec['reference']['key']
            x=teacher.current(item,data).mean(-2)
            action,velocity,pooled=supervised_action(runtime,item,spec['index'])
            z=targeter.normalize_student(pooled,[item['task_index']])
            target=targeter.target(x,[item['task_index']])
            lt=(z-target).square().mean()
            lc=z.square().mean()
            assert float(action.detach())==old['action_FM'] and float(lt.detach())==old['mean_loss']
            ga,gt,gc=[torch.autograd.grad(loss,params,allow_unused=True,retain_graph=keep)
                      for loss,keep in ((action,True),(lt,True),(lc,False))]
            start=0
            for name,group in groups.items():
                sl=slice(start,start+len(group))
                start=sl.stop
                a,t,c=norm(ga[sl]),norm(gt[sl]),norm(gc[sl])
                assert math.isclose(a,old['gradient_groups'][name]['action_norm'],rel_tol=1e-6)
                assert math.isclose(t,old['gradient_groups'][name]['mean_norm'],rel_tol=1e-6)
                assert a>0 and (t==c==0 if name=='query_LoRA' else t>0 and c>0)
                row=dict(key=item['key'],task=item['task_index'],stage=spec['stage'],group=name,
                    action_norm=a,teacher_norm=t,task_center_norm=c,teacher_task_cosine=cosine(gt[sl],gc[sl],t,c),
                    teacher_action_cosine=cosine(gt[sl],ga[sl],t,a),task_action_cosine=cosine(gc[sl],ga[sl],c,a),
                    teacher_to_task_norm=t/c if c else None,weighted_teacher_to_action=weight*t/a,
                    weighted_task_to_action=weight*c/a)
                assert all(math.isfinite(v) for v in row.values() if isinstance(v,float))
                rows.append(row)
                stream.write(json.dumps(row,allow_nan=False)+'\n')
            del ga,gt,gc,lt,lc,action,velocity,pooled,z,target
    assert len(rows)==120 and digest_state(state(runtime,opt))==before
    assert np.array_equal(physical,runtime.predict_action(fixture,81))
    assert all(v.grad is None for v in params) and runtime.teacher is None
    assert digest_state(state(runtime,opt))==before
    summaries={}
    for name in groups:
        items=[r for r in rows if r['group']==name]
        assert {(r['task'],r['stage']) for r in items}=={(t,s) for t in range(10) for s in range(3)}
        summaries[name]={key:median(r[key] for r in items) if items[0][key] is not None else None for key in
            ('teacher_task_cosine','teacher_action_cosine','task_action_cosine','teacher_to_task_norm',
             'weighted_teacher_to_action','weighted_task_to_action')}
    result=dict(job=os.environ['SLURM_JOB_ID'],allocation=allocation,global_weight=weight,summaries=summaries,
        windows=30,tasks=10,all_archived_action_teacher_losses_and_gradient_norms_reproduced=True,
        parameter_optimizer_rng_and_physical_actions_exact=True,updates=0,new_rollouts=0,Plus_inputs=0,
        plan_sha256=sha(HERE/'parameter_gradient_plan.json'),windows_sha256=sha(out/'windows.jsonl'))
    (out/'completed.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(summaries,indent=2),flush=True)


if __name__=='__main__':
    main()
