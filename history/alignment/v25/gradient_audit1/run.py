"""Actual parameter-gradient vectors; read-only weights, no optimizer or rollout."""
import argparse
import json
import os
import time
import hashlib
from .common import HERE, ROOT, read, gate


def run(step):
    import numpy as np
    import torch
    from v6.checkpoint import load
    from v6.runtime import write
    from v16.data import Windows
    from v21.data import AugmentedCache
    from v8.augmentation import augment_current
    from v12.readout import capture,same_action_noise
    from v25.train import runtime_factory
    from v25.objective import coefficient
    from v25.domain import domain_loss
    from v20.retry1.state_audit import exact
    training,old,plan,binding=gate(step)
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    out=HERE/'outputs'/f'step{step:05d}';out.mkdir(exist_ok=False)
    write(out/'status.json',dict(status='running',GPU_job=os.environ['SLURM_JOB_ID'],step=step))
    rt,opt=runtime_factory(out,old,training);del opt
    payload=load(binding['checkpoint'],rt);assert payload['step']==step
    named=[(n,p) for n,p in rt.model.named_parameters() if p.requires_grad]
    assert len(named)==342
    original={n:p.detach().cpu().clone() for n,p in named}
    assert exact(original,payload['parameters']);del payload
    versions={n:p._version for n,p in rt.model.named_parameters()}
    ids={label:{id(p) for p in module.parameters() if p.requires_grad} for label,module in
         [('video',rt.e.transformer),('readers',rt.model.action_model.bridge),('action',rt.model.action_model.native),('classifier',rt.model.domain_alignment_head)]}
    memberships={label:[i for i,(n,p) in enumerate(named) if id(p) in group] for label,group in ids.items()}
    assert sum(map(len,memberships.values()))==342 and len(memberships['classifier'])==6
    params=[p for _,p in named]
    def vectors(grads):
        result={label:torch.cat([(torch.zeros_like(params[i]) if grads[i] is None else grads[i]).float().flatten() for i in indices])
                for label,indices in memberships.items()}
        assert all(torch.isfinite(v).all() for v in result.values())
        return result
    def energy(g):
        assert g is not None and g.shape==(1,784,2048)
        current=g[:,:392].float().square().sum();future=g[:,392:].float().square().sum();total=current+future
        return dict(current=float(current),future=float(future),future_fraction=float(future/total) if total>0 else None)
    def norm_and_cos(a,b):
        an=a.norm();bn=b.norm()
        return dict(auxiliary_norm=float(an),reference_norm=float(bn),ratio=float(an/bn) if bn>0 else None,
            cosine=float(torch.dot(a,b)/(an*bn)) if an>0 and bn>0 else None)
    data=Windows('validation');cache=AugmentedCache(True);rows=[];started=time.monotonic();weight=coefficient(step-1)
    for index in plan['validation_indices']:
        item=data.get(index);current=item['current']
        for domain in plan['domains']:
            if domain=='background':aug,_=augment_current(item['background_current'],1900000+index)
            else:aug,_=cache.get(item,validation=True)
            tasks=[];domains=[];losses=[];h17=[];inputs=[]
            for label,observation in enumerate([current,aug]):
                rt.train_mode()
                features,mapping=rt.action_conditioning_pass(observation,900+index)
                memories=rt.memories(features,observation)
                torch.manual_seed(900+index);torch.cuda.manual_seed_all(900+index)
                with capture(rt.model.action_model.native) as captured:
                    action=rt.action_loss(memories,item)
                inputs.append(captured.action_inputs[0]);meta_position=captured.position_ids[0].tolist()
                if label:assert same_action_noise(inputs[0],inputs[1])
                auxiliary,meta=domain_loss(rt.model.domain_alignment_head,memories,label,weight)
                ga=torch.autograd.grad(.5*action,params+[features[17]],retain_graph=True,allow_unused=True)
                gd=torch.autograd.grad(.5*auxiliary,params+[features[17]],allow_unused=True)
                assert all(gd[i] is None for i in memberships['action'])
                tasks.append(vectors(ga[:-1]));domains.append(vectors(gd[:-1]))
                h17.append(dict(label=label,action=energy(ga[-1]),auxiliary=energy(gd[-1])))
                losses.append(dict(domain_label=label,action_FM=float(action.detach()),domain_CE=float(auxiliary.detach()),domain_correct=meta['per_example_correct']))
                del ga,gd,features,memories,action,auxiliary,captured
            task={g:tasks[0][g]+tasks[1][g] for g in memberships};auxiliary={g:domains[0][g]+domains[1][g] for g in memberships}
            video={g:torch.zeros_like(task[g]) for g in memberships};video_loss=None
            if bool(item['future_valid'].all()):
                rt.train_mode();value=rt.video_training_pass(current,item['future_rgb'],1190900+index)
                gv=torch.autograd.grad(value,params,allow_unused=True);video=vectors(gv);video_loss=float(value.detach());del gv,value
            statistics={}
            for group in ['video','readers','action']:
                statistics[group]=dict(vs_action=norm_and_cos(auxiliary[group],task[group]),
                    vs_action_plus_video=norm_and_cos(auxiliary[group],task[group]+video[group]))
            main_groups=['video','readers','action']
            av=torch.cat([auxiliary[g] for g in main_groups]);tv=torch.cat([task[g] for g in main_groups]);vv=torch.cat([video[g] for g in main_groups])
            statistics['all_policy']=dict(vs_action=norm_and_cos(av,tv),vs_action_plus_video=norm_and_cos(av,tv+vv))
            row=dict(sample=item['key'],validation_index=index,task_index=item['task_index'],episode_index=item['episode_index'],domain=domain,
                checkpoint_step=step,GRL_coefficient=weight,per_branch=losses,video_FM=video_loss,
                parameter_gradient_statistics=statistics,H17_current_future_gradient_energy=h17,
                classifier_gradient_norm=float(auxiliary['classifier'].norm()),
                native_action_has_no_direct_domain_loss_gradient=True,same_action_noise_and_time=True,action_position_ids=meta_position,
                current_RGB_sha256=[hashlib.sha256(np.stack([o.image,o.wrist_image]).tobytes()).hexdigest() for o in [current,aug]])
            rows.append(row)
            with (out/'raw.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(dict(step=step,window=item['key'],domain=domain,all_policy=statistics['all_policy'])),flush=True)
            del tasks,domains,task,auxiliary,video,av,tv,vv,inputs
    assert len(rows)==40 and len({r['episode_index'] for r in rows})==10
    assert exact(original,{n:p.detach().cpu() for n,p in rt.model.named_parameters() if p.requires_grad})
    assert versions=={n:p._version for n,p in rt.model.named_parameters()}
    assert all(p.grad is None for _,p in named)
    summary=dict(status='completed_read_only_actual_gradient_audit',GPU_job=os.environ['SLURM_JOB_ID'],step=step,
        plan_sha256=plan['identity_sha256'],checkpoint_sha256=binding['checkpoint_sha256'],windows=20,pairs=40,episode_groups=10,
        actual342_checkpoint_restore_exact=True,actual342_parameters_unchanged=True,all_frozen_and_trainable_versions_unchanged=True,
        all_parameter_grad_buffers_remain_None=True,new_optimizer_updates=0,new_rollouts=0,
        elapsed_model_seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated(),goal_achieved=False,
        scope='Supervised loss gradients on held-out demonstration states in training modes, not native sampled closed-loop action quality or causal control benefit')
    write(out/'status.json',summary)


def main():
    p=argparse.ArgumentParser();p.add_argument('--step',type=int,choices=[500,5000],required=True);p.add_argument('--check-only',action='store_true');args=p.parse_args()
    gate(args.step)
    from v21.resource import allocation
    allocation()
    if args.check_only:print('Read-only checkpoint/validation/source qualification passed');return
    run(args.step)

if __name__=='__main__':main()
