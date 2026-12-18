"""Reuse the real objective with no-op step and observe its real global clip."""
import argparse
import hashlib
import json
import os
import random
import time
import traceback
from .common import HERE,gate,sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--check-only',action='store_true');a=p.parse_args()
    from v21.resource import allocation
    allocation();plan,training,parent=gate()
    if a.check_only:return
    import numpy as np
    import torch
    from v27.revision1.train import configured_runtime
    from v6.checkpoint import rng,restore_rng
    from v16.data import Windows
    from v21.data import AugmentedCache
    from v16 import objective
    from v20.retry1.state_audit import exact
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    out=HERE/'outputs/attempt0';out.mkdir(exist_ok=False)
    status=dict(state='running_readonly_not_training',GPU_job=os.environ['SLURM_JOB_ID'],loss_evaluations=0,actual_optimizer_updates=0)
    (out/'status.json').write_text(json.dumps(status,indent=2));started=time.monotonic()
    original_clip=torch.nn.utils.clip_grad_norm_;original_getter=objective.augmented_cache
    runtime=None
    try:
        random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
        runtime=configured_runtime(out,'native_official_aug','full',training,parent)
        named=[(n,p) for n,p in runtime.model.named_parameters() if p.requires_grad]
        base=[(n,p) for n,p in named if p.dtype==torch.bfloat16];common=[(n,p) for n,p in named if p.dtype==torch.float32]
        assert len(named)==583 and len(base)==247 and len(common)==336
        assert sum(p.numel() for _,p in base)==163073544
        groups={}
        video_ids={id(p) for p in runtime.e.transformer.parameters() if p.requires_grad}
        for name,param in named:
            if name.startswith('action_model.native.'):
                group='native_base' if param.dtype==torch.bfloat16 else 'action_LoRA'
            elif name.startswith('action_model.bridge.'):group='readers'
            else:assert id(param) in video_ids;group='video_LoRA'
            groups.setdefault(group,[]).append((name,param))
        assert {g:len(v) for g,v in groups.items()}==dict(native_base=247,action_LoRA=64,readers=48,video_LoRA=224)
        def model_digest():
            h=hashlib.sha256()
            for name,tensor in runtime.model.state_dict().items():
                assert isinstance(tensor,torch.Tensor)
                h.update(name.encode());h.update(str(tensor.dtype).encode());h.update(str(tuple(tensor.shape)).encode())
                h.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
            return h.hexdigest()
        model_before=model_digest()
        versions={n:(id(p),p._version) for n,p in runtime.model.named_parameters()}
        flags=[(m,m.training) for m in runtime.model.modules()]
        hooks=[(m,len(m._forward_hooks),len(m._forward_pre_hooks)) for m in runtime.model.modules()]
        required=[(p,p.requires_grad) for p in runtime.model.parameters()]
        initial_rng=rng();prompt_cache=dict(runtime.prompt_cache);initial_mode=runtime.mode
        cache=AugmentedCache(True);objective.augmented_cache=lambda:cache;data=Windows('train')
        collected={};all_rows=[];comparisons=[]
        def norms():
            result={}
            for group,parameters in groups.items():
                gs=[p.grad.detach().float().square().sum() for _,p in parameters if p.grad is not None]
                result[group]=dict(norm=float(torch.stack(gs).sum().sqrt()) if gs else 0.,
                    gradient_tensors=len(gs))
            return result
        def observe(parameters,max_norm,*args,**kwargs):
            params=list(parameters);assert max_norm==1 and not args and not kwargs and not collected
            assert {id(p) for p in params}=={id(p) for _,p in named if p.requires_grad}
            pre=norms();raw={n:None if p.grad is None else p.grad.detach().cpu().clone() for n,p in common}
            returned=original_clip(params,max_norm);post=norms()
            collected.update(pre=pre,post=post,returned_norm=float(returned),
                native_clip_coefficient=float(torch.clamp(1./(returned+1e-6),max=1.)),raw_common=raw)
            return returned
        class NoUpdate:
            calls=0
            def zero_grad(self,set_to_none=True):
                assert set_to_none;runtime.model.zero_grad(set_to_none=True)
            def step(self):
                self.calls+=1
                assert versions=={n:(id(p),p._version) for n,p in runtime.model.named_parameters()}
        no_update=NoUpdate();torch.nn.utils.clip_grad_norm_=observe
        for mode,weight in [('native_official_aug',0.),('native_official_memory',.1)]:
            runtime.mode=mode
            for position,spec in enumerate(plan['samples']):
                index=spec['training_source_index'];item=data.get(index)
                assert item['key']==spec['sample'] and item['task_index']==spec['task_index']
                pair_rng=rng();frozen_raw=None;frozen_loss=None
                for full in (False,True):
                    restore_rng(pair_rng)
                    for _,param in base:param.requires_grad_(full)
                    assert runtime.model.action_model.native.dtype==torch.bfloat16
                    collected.clear()
                    row=objective.update(runtime,data,item,index,no_update,weight,diagnostic=False)
                    assert set(collected)=={'pre','post','returned_norm','native_clip_coefficient','raw_common'}
                    loss={k:row[k] for k in ['sample','action_loss','clean_action_loss','augmented_action_loss','alignment_loss','video_loss','augmentation']}
                    assert row['augmentation']['branch']==spec['branch']
                    raw=collected.pop('raw_common')
                    if not full:frozen_raw=raw;frozen_loss=loss
                    else:
                        assert loss==frozen_loss,'Requires-grad toggle changed forward losses'
                        different=[];max_abs=0.
                        for name,g in raw.items():
                            old=frozen_raw[name]
                            if not exact(g,old):
                                different.append(name)
                                if g is not None and old is not None:max_abs=max(max_abs,float((g-old).abs().max()))
                        comparisons.append(dict(mode=mode,sample=spec['sample'],training_source_index=index,
                            common_tensors=336,raw_common_gradients_exact=not different,
                            nonexact_gradient_tensors=different,max_absolute_difference=max_abs,forward_losses_exact=True))
                        del frozen_raw,raw
                    all_rows.append(dict(mode=mode,train_base=full,probe_sample_number=position,
                        sample=spec['sample'],dataset_task_index=spec['task_index'],branch=spec['branch'],
                        training_source_index=index,**{k:v for k,v in collected.items() if k!='raw_common'},
                        losses=loss,actual_optimizer_update=False))
                    status['loss_evaluations']+=1
                    print(dict(mode=mode,sample=spec['sample'],full=full,norm=collected['returned_norm']),flush=True)
                    (out/'status.json').write_text(json.dumps(status,indent=2))
        assert len(all_rows)==no_update.calls==80 and len(comparisons)==40
        torch.nn.utils.clip_grad_norm_=original_clip;objective.augmented_cache=original_getter
        runtime.model.zero_grad(set_to_none=True)
        for param,flag in required:param.requires_grad_(flag)
        for module,flag in flags:module.training=flag
        runtime.mode=initial_mode;runtime.prompt_cache.clear();runtime.prompt_cache.update(prompt_cache);runtime.reference_cache.clear()
        restore_rng(initial_rng)
        assert exact(initial_rng,rng()) and all(p.grad is None for p in runtime.model.parameters())
        assert versions=={n:(id(p),p._version) for n,p in runtime.model.named_parameters()}
        assert all(p.requires_grad==flag for p,flag in required)
        assert all(m.training==flag for m,flag in flags)
        assert all(len(m._forward_hooks)==a and len(m._forward_pre_hooks)==b for m,a,b in hooks)
        assert model_digest()==model_before
        result=dict(passed=True,state='completed_readonly_C0_gradient_probe_pending_CPU_admission',GPU_job=os.environ['SLURM_JOB_ID'],
            plan_sha256=plan['identity_sha256'],whole_model_sha256_before_and_after=model_before,
            all_parameter_identity_version_values_and_flags_restored=True,all_modes_hooks_RNG_restored=True,
            actual_optimizer_updates=0,no_op_step_calls=80,new_rollouts=0,new_checkpoint=False,
            conditions=all_rows,comparisons=comparisons,no_hyperparameter_or_model_change=True,
            elapsed_seconds=time.monotonic()-started,goal_achieved=False,
            limits='Fresh C0 gradient comparison,20 training windows/two augmentation families; not evidence about all later training steps or control success. Raw gradient clipping is not an effective AdamW learning-rate estimate.')
        with (out/'GPU_result.json').open('x') as f:json.dump(result,f,indent=2)
        status.update(state='completed_GPU_probe_CPU_admission_pending',passed=True)
    except Exception:
        status.update(state='failed_readonly_probe_not_policy_failure',error=traceback.format_exc());raise
    finally:
        torch.nn.utils.clip_grad_norm_=original_clip;objective.augmented_cache=original_getter
        status['elapsed_seconds']=time.monotonic()-started;(out/'status.json').write_text(json.dumps(status,indent=2))


if __name__=='__main__':main()
