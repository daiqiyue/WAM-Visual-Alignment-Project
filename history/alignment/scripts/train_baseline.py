"""Real native-head training with separate video/action passes and delta resume."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'alignment'))
from src.data import LiberoWindows
from src.runtime import CosmosRuntime


def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')


def record_sources(out):
    snapshot=out/'source_snapshot';snapshot.mkdir(exist_ok=True)
    hashes={}
    paths=list((ROOT/'alignment/src').glob('*.py'))+list((ROOT/'alignment/scripts').glob('*.py'))
    paths += [ROOT/'alignment/configs/common_training_v2.json',ROOT/'alignment/formal_protocol.json',ROOT/'phase1/wrappers/models.py',ROOT/'phase1/scripts/run_diagnostic.py']
    for source in paths:
        relative=source.relative_to(ROOT);dest=snapshot/relative
        dest.parent.mkdir(parents=True,exist_ok=True);content=source.read_bytes();dest.write_bytes(content)
        hashes[str(relative)]=hashlib.sha256(content).hexdigest()
    write(out/'source_sha256.json',hashes)


def pilot_moved_to_parallel_job(mode,run_label):
    marker=ROOT/'alignment/evidence/pilot_parallel_handoff.json'
    if run_label!='v2_pilot1000' or not marker.exists():return False
    handoff=json.loads(marker.read_text())
    moved=str(os.environ.get('SLURM_JOB_ID'))==str(handoff['source_job_id']) and mode in handoff['moved_modes']
    if moved:print('Pilot branch moved to independent Slurm job:',mode,flush=True)
    return moved


def rng_state():return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch']);torch.cuda.set_rng_state_all(state['cuda'])


def save_checkpoint(path,runtime,optimizer,scheduler,step,data):
    state={n:p.detach().cpu() for n,p in runtime.model.named_parameters() if p.requires_grad or n.startswith('svam_decouplers.')}
    payload={'C0':runtime.c0['identity_sha256'],'mode':runtime.mode,'seed':getattr(runtime,'seed',0),'action_update':getattr(runtime,'action_update','full'),'changed_parameters':state,'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'step':step,'sampler_next_index':step,'rng':rng_state(),'data_hash':data.manifest['identity_sha256'],'lora_modules':runtime.lora_names,'format':'delta-on-C0-v1'}
    temp=path.with_suffix('.partial')
    torch.save(payload,temp);temp.replace(path)
    return path.stat().st_size


def load_checkpoint(path,runtime,optimizer,scheduler,data):
    state=torch.load(path,map_location='cpu',weights_only=False)
    assert state['C0']==runtime.c0['identity_sha256'] and state['mode']==runtime.mode
    assert state.get('action_update','full')==getattr(runtime,'action_update','full')
    assert state.get('seed',0)==getattr(runtime,'seed',0),'Cross-seed resume rejected'
    assert state['data_hash']==data.manifest['identity_sha256']
    own={n:p for n,p in runtime.model.named_parameters() if p.requires_grad or n.startswith('svam_decouplers.')}
    assert set(own)==set(state['changed_parameters']),'Delta parameter coverage mismatch'
    with torch.no_grad():
        for name,p in own.items():
            assert p.shape==state['changed_parameters'][name].shape
            p.copy_(state['changed_parameters'][name].to(p.device))
    optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
    restore_rng(state['rng'])
    assert state['step']==state['sampler_next_index']
    return state['step']


def update(runtime,data,index,optimizer,scheduler,seed):
    total_start=time.perf_counter()
    window=data.get(index)
    runtime.model.action_model.train();runtime.e.transformer.train(runtime.video_trainable)
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
    features,mapping=runtime.action_conditioning_pass(window['current'],seed+index)
    action_loss=runtime.action_loss(features[17],window)
    assert torch.isfinite(action_loss)
    action_loss.backward()
    del features
    if runtime.video_trainable:
        video_loss=runtime.video_training_pass(window['current'],window['future_rgb'],seed+index+10000)
        assert torch.isfinite(video_loss) and video_loss.requires_grad
        video_loss.backward()
    else:
        with torch.no_grad():video_loss=runtime.video_training_pass(window['current'],window['future_rgb'],seed+index+10000)
    parameters=[p for p in runtime.model.parameters() if p.requires_grad]
    grad_norm=torch.nn.utils.clip_grad_norm_(parameters,1.0)
    assert torch.isfinite(grad_norm)
    lora_grad=sum(float(p.grad.float().norm()) for n,p in runtime.e.transformer.named_parameters() if 'lora_' in n and p.grad is not None)
    assert all(p.grad is None for p in runtime.model.parameters() if not p.requires_grad),'Frozen parameter has gradient'
    if runtime.video_trainable:assert lora_grad>0,'Video LoRA not reached by training objectives'
    optimizer.step();scheduler.step();torch.cuda.synchronize()
    return {'step':index+1,'sample_key':window['key'],'task_index':window['task_index'],'action_loss':float(action_loss.detach()),'video_loss':float(video_loss.detach()),'grad_norm':float(grad_norm),'video_lora_grad_norm_sum':lora_grad,'seconds':time.perf_counter()-start,'total_update_wall_seconds':time.perf_counter()-total_start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'mapping':mapping}


def tests(runtime,window):
    runtime.model.eval()
    identity=runtime.audit_action_lora_identity(window['current']) if runtime.action_update=='lora' else {}
    with torch.no_grad():
        first,mapping=runtime.action_conditioning_pass(window['current'],81)
        original=first[17].detach().clone()
        # Full GT lives only in a different loss dictionary; public condition accepts no GT.
        replaced={**window,'future_rgb':255-window['future_rgb']}
        second,_=runtime.action_conditioning_pass(replaced['current'],81)
        assert torch.equal(original,second[17]),'GT replacement changed action condition'
        a=runtime.predict_action(window['current'],81)
        b=runtime.predict_action(replaced['current'],81)
        assert np.array_equal(a,b),'GT replacement changed actions'
        prepared=runtime.prepare_current(window['current'],81,20)
        sigma20=float(prepared['scheduler'].sigmas[0].to(dtype=runtime.e.transformer.dtype))
        assert sigma20==mapping['sigma'],'One-step and full-sample start sigma differ'
        one=runtime.prepare_current(window['current'],81,1)
        assert torch.equal(one['z'],prepared['z']) and torch.equal(one['cond'],prepared['cond']),'Sampling setup changed initial noise or anchor'
    assert original.shape[1]==np.prod(mapping['latent_shape'][2:])//4,'Unexpected token layout'
    result={**identity,'future_leakage_features':True,'future_leakage_actions':True,'same_first_sigma_steps1_and20':True,'feature_shape':list(original.shape),'feature_dtype':str(original.dtype),'action_shape':list(a.shape),'mapping':mapping,'teacher_input_to_condition':False}
    if runtime.video_trainable:
        runtime.e.transformer.train();runtime.model.action_model.train()
        runtime.model.zero_grad(set_to_none=True)
        features,_=runtime.action_conditioning_pass(window['current'],81)
        loss=runtime.action_loss(features[17],window);loss.backward()
        reached=[n for n,p in runtime.e.transformer.named_parameters() if 'lora_' in n and p.grad is not None and float(p.grad.float().norm())>0]
        assert reached,'Action loss cannot update policy-used video representation'
        result['action_only_video_gradient_nonzero']=True;result['action_reached_lora_parameters']=reached
        runtime.model.zero_grad(set_to_none=True)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['continued_baseline','frozen_video_baseline'],required=True);parser.add_argument('--updates',type=int,default=2);parser.add_argument('--seed',type=int,default=0);parser.add_argument('--resume');parser.add_argument('--run-label');parser.add_argument('--action-update',choices=['full','lora'],default='full');parser.add_argument('--learning-rate',type=float,default=1e-4);args=parser.parse_args()
    if pilot_moved_to_parallel_job(args.mode,args.run_label):return
    out=ROOT/'alignment/outputs'/args.mode/f'seed{args.seed}'
    if args.run_label:out=out/args.run_label
    out.mkdir(parents=True,exist_ok=True)
    status={'mode':args.mode,'seed':args.seed,'action_update':args.action_update,'learning_rate':args.learning_rate,'status':'running','job_id':os.environ.get('SLURM_JOB_ID'),'updates_completed':0,'exceptions':[]}
    record_sources(out)
    snapshot=out/'source_snapshot';snapshot.mkdir(exist_ok=True)
    status['source_sha256']={}
    for source in [Path(__file__),ROOT/'alignment/src/runtime.py',ROOT/'alignment/src/data.py']:
        content=source.read_bytes();(snapshot/source.name).write_bytes(content)
        status['source_sha256'][source.name]=hashlib.sha256(content).hexdigest()
    write(out/'status.json',status)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    try:
        start=time.perf_counter();runtime=CosmosRuntime(out,args.mode,action_update=args.action_update,seed=args.seed);status['load_seconds']=time.perf_counter()-start
        data=LiberoWindows('train');window=data.get(0)
        write(out/'tests.json',tests(runtime,window))
        # Diagnostic backwards/LoRA initialization must not shift action-training RNG
        # differently between branches with the same training seed.
        random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
        params=[p for p in runtime.model.parameters() if p.requires_grad]
        optimizer=torch.optim.AdamW(params,lr=args.learning_rate,betas=(0.9,0.95),weight_decay=1e-8)
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:1.0)
        assert {id(p) for group in optimizer.param_groups for p in group['params']}=={id(p) for p in params}
        step=load_checkpoint(Path(args.resume),runtime,optimizer,scheduler,data) if args.resume else 0
        status['updates_completed']=step
        for index in range(step,args.updates):
            row=update(runtime,data,index,optimizer,scheduler,args.seed)
            with (out/'updates.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True);status['updates_completed']=index+1;write(out/'status.json',status)
            if (index+1)%100==0:save_checkpoint(out/'latest.pt',runtime,optimizer,scheduler,index+1,data)
        checkpoint=out/'latest.pt'
        status['checkpoint_bytes']=save_checkpoint(checkpoint,runtime,optimizer,scheduler,args.updates,data)
        # Deterministic save -> load -> resume -> next complete optimizer update.
        expected=update(runtime,data,args.updates,optimizer,scheduler,args.seed)
        expected_parameters={n:p.detach().clone() for n,p in runtime.model.named_parameters() if p.requires_grad}
        restored_step=load_checkpoint(checkpoint,runtime,optimizer,scheduler,data)
        assert restored_step==args.updates
        actual=update(runtime,data,restored_step,optimizer,scheduler,args.seed)
        errors={n:float((p-expected_parameters[n]).abs().max()) for n,p in runtime.model.named_parameters() if p.requires_grad}
        max_error=max(errors.values())
        write(out/'resume_diagnostics.json',{'expected':expected,'actual':actual,
            'parameter_max_abs_difference':max_error,
            'largest_parameter_errors':sorted(errors.items(),key=lambda item:item[1],reverse=True)[:10],
            'deterministic_algorithms':torch.are_deterministic_algorithms_enabled()})
        assert max_error<=1e-5,f'Resumed update differs: {max_error}'
        status['resume_test']={'passed':True,'next_sample_same':actual['sample_key']==expected['sample_key'],'loss_abs_difference':abs(actual['action_loss']-expected['action_loss']),'parameter_max_abs_difference':max_error,'optimizer_scheduler_rng_sampler_restored':True}
        del expected_parameters
        # Leave latest at the advertised update count, not the extra resume-test update.
        load_checkpoint(checkpoint,runtime,optimizer,scheduler,data)
        runtime.model.eval()
        validation=LiberoWindows('validation');metrics=[]
        validation_rng=rng_state();torch.manual_seed(900);torch.cuda.manual_seed_all(900)
        for i in range(min(10,len(validation.episodes))):
            item=validation.get(i)
            with torch.no_grad():f,_=runtime.action_conditioning_pass(item['current'],900+i);loss=runtime.action_loss(f[17],item)
            metrics.append({'sample':item['key'],'action_loss':float(loss)})
        restore_rng(validation_rng)
        write(out/'validation.json',{'mean_action_loss':sum(x['action_loss'] for x in metrics)/len(metrics),'samples':metrics,'selection_scope':'post-training validation; not unseen by released C0'})
        status['status']='completed'
    except Exception:
        status['status']='failed';status['exceptions'].append(traceback.format_exc());raise
    finally:write(out/'status.json',status)


if __name__=='__main__':main()
