"""Actual actor-memory/parameter gradients, no optimizer, no new policy execution."""
import argparse
import gc
import json
import os
import random
import sys
import time
import traceback
from .common import HERE,ROOT,gate,read,sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['historical','balanced'],required=True);p.add_argument('--check-only',action='store_true');args=p.parse_args()
    from v21.resource import allocation
    allocation();plan,old=gate()
    from v21.training_common import completed
    proof=read(HERE/'CPU_qualification.json');assert proof['passed'] and proof['plan_sha256']==plan['identity_sha256'];completed(proof['CPU_job'])
    from v16.launch_training import cache_gate
    cache_gate(old);assert 'torch' not in sys.modules
    models=[m for m in plan['models'] if (m['key']=='v23_balanced')==(args.phase=='balanced')]
    if args.phase=='balanced':
        from v23.evaluation.common import admitted_model
        admitted=admitted_model();assert admitted['step']==5000
    if args.check_only:print('Owned actual GPU and frozen read-only gradient scope qualified; no training/rollout');return
    import numpy as np
    import torch
    from v6.runtime import write
    from v6.checkpoint import rng,restore_rng
    from v20.retry1.state_audit import exact
    from v21.evaluation.evaluator import runtime as v21_runtime,checked_load
    from v22.evaluation.evaluator import runtime as v22_runtime
    from v23.evaluation.evaluator import runtime as v23_runtime
    from v16.data import Windows
    from v21.data import AugmentedCache
    from v22.importance import consistency,summaries,token_weights as global_weights
    from v8.train import set_action_noise
    from v12.readout import capture,same_action_noise
    from .algebra import add,statistics,importance
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    assert torch.cuda.device_count()==1 and 'H100' in torch.cuda.get_device_name(0)
    out=HERE/'outputs'/args.phase/'attempt0';out.mkdir(parents=True,exist_ok=True)
    assert not (out/'status.json').exists(),'Preserve previous attempts; no silent retry'
    status=dict(state='running_readonly_diagnostic',GPU_job=os.environ['SLURM_JOB_ID'],models_completed=0,windows_completed=0,optimizer_updates=0,new_rollouts=0,plan_sha256=plan['identity_sha256'])
    write(out/'status.json',status);start=time.monotonic();runtime=None
    try:
        data=Windows('train');cache=AugmentedCache(True)
        for spec in models:
            directory=out/spec['key'];directory.mkdir(exist_ok=False)
            random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
            factory=v22_runtime if spec['key']=='v22_global' else v23_runtime if spec['key']=='v23_balanced' else v21_runtime
            runtime=factory(directory,spec['mode'],0,False)
            if spec['checkpoint']:
                checkpoint=admitted['checkpoint'] if spec['key']=='v23_balanced' else spec['checkpoint']
                expected=admitted['sha256'] if spec['key']=='v23_balanced' else spec['checkpoint_sha256']
                assert sha(checkpoint)==expected
                payload=checked_load(checkpoint,runtime)
                original=payload['parameters'];del payload
            else:
                checkpoint=None;expected=None
                original={n:p.detach().cpu().clone() for n,p in runtime.model.named_parameters() if p.requires_grad}
            named=[(n,p) for n,p in runtime.model.named_parameters() if p.requires_grad];parameters=[p for _,p in named]
            assert len(named)==336 and all(p.dtype==torch.float32 for p in parameters)
            assert runtime.teacher is None and not hasattr(runtime.model,'alignment_projector')
            ids=[{id(p) for p in module.parameters() if p.requires_grad} for module in [runtime.e.transformer,runtime.model.action_model.bridge,runtime.model.action_model.native]]
            groups={name:[i for i,p in enumerate(parameters) if id(p) in values] for name,values in zip(['video_LoRA','readers','action_LoRA'],ids)}
            assert [len(groups[k]) for k in ['video_LoRA','readers','action_LoRA']]==[224,48,64]
            assert set.union(*ids)=={id(p) for p in parameters} and not any(ids[i]&ids[j] for i in range(3) for j in range(i))
            groups['shared_representation']=groups['video_LoRA']+groups['readers'];groups['all336']=list(range(336))
            versions={n:(id(p),p._version) for n,p in runtime.model.named_parameters()}
            flags=[(m,m.training) for m in runtime.model.modules()]
            hooks=[(m,tuple(m._forward_hooks),tuple(m._forward_pre_hooks)) for m in runtime.model.modules()]
            global_rng=rng();records=[];torch.cuda.reset_peak_memory_stats()
            write(directory/'binding.json',dict(key=spec['key'],checkpoint=checkpoint,checkpoint_sha256=expected,
                fixed_training_step=spec['step'],actual_auxiliary=spec['actual_auxiliary'],trainable_tensors=336,groups={k:len(v) for k,v in groups.items()},all_source_restore_exact=True))
            for chosen in plan['samples']:
                index=chosen['index'];item=data.get(index)
                assert item['key']==chosen['sample'] and item['task_index']==chosen['dataset_task_index'] and item['split']=='train'
                augmented,augmeta=cache.get(item,index=index)
                assert augmeta['branch']==chosen['actual_augmentation_branch'] and not augmeta['uses_future']
                runtime.train_mode();assert all(p.grad is None for p in parameters)
                features,mapping=runtime.action_conditioning_pass(item['current'],100000+index)
                memories=runtime.memories(features,item['current']);target=[m.detach() for m in memories]
                set_action_noise(index)
                with capture(runtime.model.action_model.native) as captured:clean=runtime.action_loss(memories,item)
                clean_input=captured.action_inputs[0]
                before_vjp=rng();mg=torch.autograd.grad(clean,memories,retain_graph=True,create_graph=False)
                weights=importance(mg)
                assert exact(before_vjp,rng()) and all(p.grad is None for p in parameters)
                assert all(torch.equal(a,b) for a,b in zip(weights['global'],global_weights(clean,memories)))
                clean_value=float(clean.detach());clean_theta=torch.autograd.grad(.5*clean,parameters,allow_unused=True)
                weights_summary={k:summaries(v) for k,v in weights.items()}
                if spec['key']=='C0' and index==0:
                    old_row=json.loads((ROOT/'alignment/v22/outputs/action_gradient_weighted_smoke16_attempt0/native_official_memory/seed0/updates.jsonl').read_text().splitlines()[0])
                    assert clean_value==old_row['clean_action_loss'] and weights_summary['global']==old_row['action_gradient_weights']
                    balanced_row=json.loads((ROOT/'alignment/v23/outputs/time_balanced_smoke16_attempt0/native_official_memory/seed0/updates.jsonl').read_text().splitlines()[0])
                    assert weights_summary['time_balanced']==balanced_row['action_gradient_weights']
                del clean,memories,features,captured,mg
                features,augmapping=runtime.action_conditioning_pass(augmented,100000+index)
                assert mapping==augmapping
                memories=runtime.memories(features,augmented);set_action_noise(index)
                with capture(runtime.model.action_model.native) as captured:action=runtime.action_loss(memories,item)
                assert same_action_noise(clean_input,captured.action_inputs[0])
                action_value=float(action.detach())
                if spec['key']=='C0' and index==0:assert action_value==old_row['augmented_action_loss']
                augmented_memory_grad=torch.autograd.grad(.5*action,memories,retain_graph=True)
                action_theta=add(clean_theta,torch.autograd.grad(.5*action,parameters,retain_graph=True,allow_unused=True))
                losses={};aux_theta={};memory_rows=[]
                for formulation,w in weights.items():
                    value=consistency(memories,target,w);assert torch.isfinite(value)
                    losses[formulation]=float(value.detach())
                    gradient=torch.autograd.grad(.1*value,memories,retain_graph=True)
                    aux_theta[formulation]=torch.autograd.grad(.1*value,parameters,retain_graph=True,allow_unused=True)
                    assert all(aux_theta[formulation][i] is None for i in groups['action_LoRA'])
                    for depth,(a,b) in enumerate(zip(augmented_memory_grad,gradient)):
                        ga=a.reshape(1,2,14,28,2048);gb=b.reshape(1,2,14,28,2048)
                        slices={'all':(a,b),'current_external':(ga[:,0,:,:14],gb[:,0,:,:14]),'current_wrist':(ga[:,0,:,14:],gb[:,0,:,14:]),
                            'future_external':(ga[:,1,:,:14],gb[:,1,:,:14]),'future_wrist':(ga[:,1,:,14:],gb[:,1,:,14:])}
                        for region,(x,y) in slices.items():memory_rows.append(dict(formulation=formulation,memory_index=depth,region=region,**statistics((x,),(y,))))
                    del value,gradient
                del features,memories,target,action,captured,clean_input,augmented_memory_grad
                video_value=None;video_theta=(None,)*len(parameters)
                if bool(item['future_valid'].all()):
                    video=runtime.video_training_pass(item['current'],item['future_rgb'],110000+index)
                    assert torch.isfinite(video);video_value=float(video.detach())
                    video_theta=torch.autograd.grad(video,parameters,allow_unused=True);del video
                total_task=add(action_theta,video_theta)
                parameter_rows=[]
                for formulation,g in aux_theta.items():
                    for reference,label in [(action_theta,'half_clean_plus_half_augmented_action'),(total_task,'action_plus_available_video')]:
                        for group,indices in groups.items():parameter_rows.append(dict(formulation=formulation,reference=label,parameter_group=group,**statistics(reference,g,indices)))
                assert all(p.grad is None for p in parameters)
                restore_rng(global_rng);assert exact(global_rng,rng())
                row=dict(model=spec['key'],sample=item['key'],training_index=index,dataset_task_index=item['task_index'],raw_task_id=chosen['raw_task_id'],instruction=item['current'].instruction,
                    augmentation=augmeta,clean_action_loss=clean_value,augmented_action_loss=action_value,video_loss=video_value,
                    raw_relative_memory_losses=losses,diagnostic_lambda=.1,actual_trained_auxiliary=spec['actual_auxiliary'],weights=weights_summary,
                    parameter_gradients=parameter_rows,memory_gradients=memory_rows,
                    mapping=mapping,position_ids=list(range(8)),same_action_noise_and_time=True,teacher_and_weights_stopgradient=True,
                    no_parameter_grad_accumulation=True,RNG_restored=True,optimizer_updates=0,new_rollouts=0)
                with (directory/'rows.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                records.append(row);status['windows_completed']+=1;write(out/'status.json',status)
                print(json.dumps(dict(model=spec['key'],index=index,windows=status['windows_completed'],no_updates=True)),flush=True)
                del clean_theta,action_theta,video_theta,total_task,aux_theta,weights
            for m,flag in flags:m.training=flag
            assert all(torch.equal(p.detach().cpu(),original[n]) for n,p in named)
            assert versions=={n:(id(p),p._version) for n,p in runtime.model.named_parameters()}
            assert all(tuple(m._forward_hooks)==a and tuple(m._forward_pre_hooks)==b for m,a,b in hooks)
            assert exact(global_rng,rng()) and all(p.grad is None for p in parameters)
            write(directory/'read_only_proof.json',dict(passed=True,windows=len(records),all336_parameters_exact=True,
                all_frozen_and_trainable_parameter_id_versions_unchanged=True,all_modes_hooks_RNG_restored=True,
                no_optimizer_created_or_updates=True,no_parameter_grad_accumulation=True,C0_first_native_losses_weights_exact=spec['key']=='C0',
                peak_Torch_allocated_bytes=torch.cuda.max_memory_allocated(),checkpoint_sha256=expected))
            status['models_completed']+=1;write(out/'status.json',status)
            del runtime,parameters,named,original,records,flags,hooks
            gc.collect();torch.cuda.empty_cache();runtime=None
        assert status['windows_completed']==len(models)*20 and status['models_completed']==len(models)
        status['state']='completed_GPU_readonly_CPU_admission_pending'
    except Exception:
        status.update(state='failed_readonly_diagnostic_not_policy_failure',error=traceback.format_exc());raise
    finally:
        status['elapsed_seconds']=time.monotonic()-start;write(out/'status.json',status)

if __name__=='__main__':main()
