"""Bounded, measured development training; never reads v3 final outcomes."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import time
import traceback
import numpy as np
import torch
from .runtime import Runtime, BASE, ROOT, MODES, write
from .data import Windows
from .checkpoint import save, load, rng, restore_rng, source_identity

def optimizer_for(runtime):
    head=list(runtime.model.action_model.parameters())
    others=[p for n,p in runtime.model.named_parameters()
            if p.requires_grad and not n.startswith('action_model.')]
    groups=[dict(params=head,lr=1e-4,name='full_scratch_action_head_and_bridge')]
    if others:groups.append(dict(params=others,lr=1e-5,name='video_LoRA_or_method_modules'))
    return torch.optim.AdamW(groups,betas=(.9,.95),weight_decay=1e-8)

def update(runtime,data,item,index,optimizer,weight=.1,diagnostic=False):
    started=time.perf_counter();torch.cuda.reset_peak_memory_stats();runtime.train_mode()
    optimizer.zero_grad(set_to_none=True)
    noise=index+runtime.seed*1000000
    target=runtime.teacher.targets(item,data) if runtime.teacher else None
    features,mapping=runtime.action_conditioning_pass(item['current'],100000+noise)
    memories=runtime.memories(features,item['current'])
    torch.manual_seed(500000+noise);torch.cuda.manual_seed_all(500000+noise)
    action=runtime.action_loss(memories,item)
    alignment=runtime.alignment_loss(features,target,item['future_valid'])
    total=action+weight*alignment
    assert torch.isfinite(total)
    checks=None
    if diagnostic:
        checks={'routing':list(runtime.model.action_model.routing_trace),
                'mapping':mapping,'teacher_requires_grad':False if runtime.teacher is None else any(p.requires_grad for p in runtime.teacher.model.parameters())}
        assert checks['routing']==list(range(8))
        if runtime.video_trainable:
            action_grad=torch.autograd.grad(action,features[8],retain_graph=True)[0]
            checks['action_gradient_H8_norm']=float(action_grad.float().norm())
            assert checks['action_gradient_H8_norm']>0
        if target is not None:
            align_grad=torch.autograd.grad(weight*alignment,features[8],retain_graph=True)[0]
            checks['weighted_alignment_gradient_H8_norm']=float(align_grad.float().norm())
            assert checks['weighted_alignment_gradient_H8_norm']>0
            head_param=next(runtime.model.action_model.parameters())
            assert torch.autograd.grad(alignment,head_param,retain_graph=True,allow_unused=True)[0] is None
            checks['teacher_and_alignment_projector_are_not_action_inputs']=True
    total.backward()
    del features,memories,total
    video_value=None
    if runtime.video_trainable and bool(item['future_valid'].all()):
        video=runtime.video_training_pass(item['current'],item['future_rgb'],110000+noise)
        assert torch.isfinite(video);video.backward();video_value=float(video.detach())
    trainable=[p for p in runtime.model.parameters() if p.requires_grad]
    norm=torch.nn.utils.clip_grad_norm_(trainable,1)
    assert torch.isfinite(norm)
    if diagnostic:
        checks['head_gradient_norm']=float(torch.sqrt(sum((p.grad.float().square().sum() for p in runtime.model.action_model.parameters() if p.grad is not None))))
        assert checks['head_gradient_norm']>0
        video_parameters=[p for n,p in runtime.e.transformer.named_parameters() if p.requires_grad and 'lora_' in n]
        checks['video_gradient_norm']=float(torch.sqrt(sum((p.grad.float().square().sum() for p in video_parameters if p.grad is not None)))) if video_parameters else None
        if runtime.video_trainable:assert checks['video_gradient_norm']>0
    optimizer.step();torch.cuda.synchronize()
    return dict(step=index+1,sample=item['key'],task_index=item['task_index'],episode_index=item['episode_index'],
                action_loss=float(action.detach()),alignment_loss=float(alignment.detach()),video_loss=video_value,
                alignment_weight=weight,grad_norm=float(norm),seconds=time.perf_counter()-started,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),diagnostics=checks)

@torch.no_grad()
def validate(runtime,data,indices):
    before=rng();runtime.model.eval();rows=[]
    for position,i in enumerate(indices):
        item=data.get(i)
        features,_=runtime.action_conditioning_pass(item['current'],900+i)
        memories=runtime.memories(features,item['current'])
        torch.manual_seed(900+i);torch.cuda.manual_seed_all(900+i)
        action=runtime.action_loss(memories,item)
        row=dict(sample=item['key'],task_index=item['task_index'],action_loss=float(action))
        if runtime.teacher:
            target=runtime.teacher.targets(item,data)
            row['alignment_loss']=float(runtime.alignment_loss(features,target,item['future_valid']))
        rows.append(row)
    restore_rng(before)
    result=dict(mean_action_loss=float(np.mean([x['action_loss'] for x in rows])),samples=rows,
                windows=len(rows),episodes=len({x['sample'].split(':')[0] for x in rows}))
    if runtime.teacher:result['mean_alignment_loss']=float(np.mean([x['alignment_loss'] for x in rows]))
    return result

def run(args,mode):
    out=BASE/'outputs'/args.label/mode/f'seed{args.seed}'
    out.mkdir(parents=True,exist_ok=True)
    assert not (out/'status.json').exists() or args.resume,'Refuse overwrite; choose a new attempt label'
    status=dict(status='running',mode=mode,seed=args.seed,updates_completed=0,
                planned_updates=args.updates,small_fit=args.small_fit,job_id=os.environ['SLURM_JOB_ID'],
                no_new_final_evaluation=True)
    write(out/'status.json',status)
    runtime=None;started=time.monotonic()
    try:
        gc.collect();torch.cuda.empty_cache()
        random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
        runtime=Runtime(out,mode,args.seed);status['GPU']=torch.cuda.get_device_name()
        optimizer=optimizer_for(runtime);data=Windows('train');validation=Windows('validation')
        val_indices=[]
        for task in range(10):
            index=next(i for i,ep in enumerate(validation.episodes) if ep['task_index']==task)
            val_indices.extend([2*index,2*index+1])
        validation_specs=[validation.spec(i) for i in val_indices]
        train_specs=[data.spec(i) for i in range(4)] if args.small_fit else None
        protocol=dict(validation_indices=val_indices,validation_specs=validation_specs,
                      small_fit_train_specs=train_specs,split_sha256=json.loads((ROOT/'dataset_split_v3.json').read_text())['identity_sha256'],
                      selection='fixed first episode per task, 25% and75%; no v3 final',
                      head_lr=1e-4,video_or_method_lr=1e-5,alignment_weight=args.weight,
                      planned_updates=args.updates,source_identity=source_identity())
        write(out/'protocol.json',protocol)
        import shutil
        for source in BASE.glob('*.py'):
            destination=out/'source_snapshot'/source.name;destination.parent.mkdir(exist_ok=True)
            if destination.exists():assert destination.read_bytes()==source.read_bytes()
            else:shutil.copyfile(source,destination)
        step=0
        if args.resume:
            state=load(Path(args.resume),runtime,optimizer);step=state['step']
            data.coverage=set(state['coverage']['windows']);data.episodes_used=set(state['coverage']['episodes'])
        def measurement(step):
            metrics=validate(runtime,validation,val_indices)
            write(out/f'validation_{step:05d}.json',metrics)
            with (out/'validation_curve.jsonl').open('a') as stream:stream.write(json.dumps(dict(step=step,**{k:v for k,v in metrics.items() if k!='samples'}))+'\n')
            if args.small_fit:
                probe=validate(runtime,data,list(range(4)))
                write(out/f'train_probe_{step:05d}.json',probe)
            runtime.reference_cache.clear()
        if step==0:
            # Repeated future labels never enter this action path.
            item=data.get(0);runtime.model.eval()
            with torch.no_grad():
                first,mapping=runtime.action_conditioning_pass(item['current'],123)
                second,_=runtime.action_conditioning_pass(item['current'],123)
                assert all(torch.equal(first[k],second[k]) for k in runtime.required_layers)
                assert all(first[k].shape==(1,784,2048) for k in runtime.required_layers)
            write(out/'input_contract.json',dict(current_only_RGB_but_future_noise_slots=True,
                  identical_noise_exact_hidden_repeat=True,actual_shapes={str(k):list(v.shape) for k,v in first.items()},
                  mapping=mapping,action_path_accepts_only_current_observation=True,GT_future_allowed_only_in_teacher_and_video_loss=True))
            del first,second
            measurement(0)
        for index in range(step,args.updates):
            item=data.get(index%4 if args.small_fit else index)
            row=update(runtime,data,item,index,optimizer,args.weight,diagnostic=(index==step))
            with (out/'updates.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
            status['updates_completed']=index+1
            if (index+1)%10==0:
                write(out/'status.json',status);print(json.dumps(dict(mode=mode,**{k:v for k,v in row.items() if k!='diagnostics'})),flush=True)
            if index+1 in sorted(set([args.updates//2,args.updates])):
                measurement(index+1)
            if (index+1)%250==0:
                save(out/'latest.pt',runtime,optimizer,index+1,data.coverage_report())
        status['checkpoint_bytes']=save(out/'latest.pt',runtime,optimizer,args.updates,data.coverage_report())
        # Compare all trainable tensors and optimizer state after the same next update.
        item=data.get(args.updates%4 if args.small_fit else args.updates)
        expected=update(runtime,data,item,args.updates,optimizer,args.weight)
        reference={n:p.detach().cpu().clone() for n,p in runtime.model.named_parameters() if p.requires_grad}
        load(out/'latest.pt',runtime,optimizer)
        actual=update(runtime,data,item,args.updates,optimizer,args.weight)
        maximum=max(float((p.detach().cpu()-reference[n]).abs().max()) for n,p in runtime.model.named_parameters() if p.requires_grad)
        assert maximum==0 and actual['action_loss']==expected['action_loss'],(maximum,actual['action_loss'],expected['action_loss'])
        load(out/'latest.pt',runtime,optimizer)
        status['resume_test']=dict(passed=True,parameter_max_abs_difference=maximum,loss_abs_difference=0)
        if args.small_fit:
            before=json.loads((out/'train_probe_00000.json').read_text())['mean_action_loss']
            after=json.loads((out/f'train_probe_{args.updates:05d}.json').read_text())['mean_action_loss']
            status['small_fit']=dict(initial=before,final=after,improved=after<before)
        # Inference runs the actual four-step native action sampler, with eight routed depths per step.
        a=runtime.predict_action(item['current'],81)
        b=runtime.predict_action(item['current'],81)
        assert a.shape==(8,7) and np.isfinite(a).all() and np.array_equal(a,b)
        assert runtime.model.action_model.routing_trace==list(range(8))*4
        status['inference_test']=dict(shape=list(a.shape),exact_repeat=True,routing=list(runtime.model.action_model.routing_trace))
        np.save(out/'smoke_actions.npy',a)
        saved=torch.load(out/'latest.pt',map_location='cpu',weights_only=False)
        write(out/'coverage.json',saved['coverage'])
        status['status']='completed'
    except Exception:
        status['status']='failed';status['error']=traceback.format_exc();raise
    finally:
        status['elapsed_seconds']=time.monotonic()-started
        write(out/'status.json',status)
        del runtime;gc.collect();torch.cuda.empty_cache()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--modes',nargs='+',choices=MODES,required=True)
    parser.add_argument('--label',required=True)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--updates',type=int,default=64)
    parser.add_argument('--small-fit',action='store_true')
    parser.add_argument('--resume')
    parser.add_argument('--weight',type=float,default=.1)
    args=parser.parse_args()
    assert not args.resume or len(args.modes)==1
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    for mode in args.modes:run(args,mode)

if __name__=='__main__':main()
