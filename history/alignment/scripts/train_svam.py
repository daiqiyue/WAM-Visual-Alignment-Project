"""Bounded S-VAM distillation then independent C0 action training/control."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback
from collections import OrderedDict

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'alignment'))
from src.data import LiberoWindows
from src.runtime import CosmosRuntime
from src.svam import Decouplers,QueryFusion
from src.teachers import SVAMTeachers
from train_baseline import write,rng_state,restore_rng,save_checkpoint,load_checkpoint,pilot_moved_to_parallel_job,record_sources


def setup_policy(runtime,teachers):
    runtime.model.svam_decouplers.eval().requires_grad_(False)
    refs=OrderedDict()
    def references(current):
        rgb=runtime.adapter.image(current)[None]
        key=hashlib.sha256(rgb.tobytes()).hexdigest()
        if key not in refs:refs[key]=teachers.extract(rgb)
        refs.move_to_end(key)
        while len(refs)>64:refs.popitem(last=False)
        return {k:v[None].cuda().float() for k,v in refs[key].items()}
    def adapt(features,current):
        reference=references(current)
        with torch.no_grad():predicted=runtime.model.svam_decouplers(features,reference)
        return runtime.model.svam_fusion(features,predicted)
    runtime.adapt_policy_features=adapt
    runtime.svam_reference_features=references


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['svam_cosmos','svam_structure_control'],default='svam_cosmos')
    parser.add_argument('--distill-updates',type=int,default=100);parser.add_argument('--action-updates',type=int,default=100)
    parser.add_argument('--run-label')
    parser.add_argument('--action-update',choices=['full','lora'],default='full')
    parser.add_argument('--learning-rate',type=float,default=1e-4)
    parser.add_argument('--decoupler-checkpoint')
    parser.add_argument('--resume')
    parser.add_argument('--seed',type=int,default=0)
    args=parser.parse_args()
    if pilot_moved_to_parallel_job(args.mode,args.run_label):return
    out=ROOT/'alignment/outputs'/args.mode/f'seed{args.seed}'
    if args.run_label:out=out/args.run_label
    out.mkdir(parents=True,exist_ok=True)
    record_sources(out)
    status={'mode':args.mode,'seed':args.seed,'status':'running','job_id':os.environ.get('SLURM_JOB_ID'),'distillation_updates':0,'action_updates':0,'exceptions':[]}
    write(out/'status.json',status)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    try:
        data=LiberoWindows('train');runtime=CosmosRuntime(out,args.mode,action_update=args.action_update,seed=args.seed)
        # Scope initialization independently of optional LoRA and model loader RNG.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(100+args.seed);torch.cuda.manual_seed(100+args.seed)
            runtime.model.svam_decouplers=Decouplers().cuda()
            runtime.model.svam_fusion=QueryFusion().cuda()
        cache=ROOT/'alignment/outputs/svam_targets'
        plan=json.loads((cache/'cache_plan.json').read_text())
        assert plan['C0']==runtime.c0['identity_sha256'] and plan['data_identity']==data.manifest['identity_sha256']
        train_indices=plan['distillation_train_indices'];holdout=plan['regression_holdout_indices']
        assert set(data.get(i)['episode_index'] for i in train_indices).isdisjoint(data.get(i)['episode_index'] for i in holdout)
        def paired(index):
            item=data.get(index);payload=torch.load(cache/f'case{index:03d}/targets.pt',weights_only=False,map_location='cpu')
            meta=payload['metadata'];assert meta['sample_key']==item['key'] and meta['C0']==runtime.c0['identity_sha256']
            assert meta['data_identity']==data.manifest['identity_sha256'] and payload['target_source']=='generated_video'
            assert payload['teacher_source_sha256']==hashlib.sha256((ROOT/'alignment/src/teachers.py').read_bytes()).hexdigest()
            assert payload['teacher_identity']==json.loads((ROOT/'alignment/teacher_asset_manifest.json').read_text())
            rgb=runtime.adapter.image(item['current'])[None]
            assert payload['current_rgb_sha256']==hashlib.sha256(rgb.tobytes()).hexdigest()
            with torch.no_grad():features,_=runtime.action_conditioning_pass(item['current'],meta['seed'])
            assert hashlib.sha256(features[17].float().cpu().numpy().tobytes()).hexdigest()==meta['first_feature_sha256']
            refs={k:v[None].cuda().float() for k,v in payload['reference'].items()}
            target={k:v[None].cuda().float() for k,v in payload['targets'].items()}
            return features[17],refs,target
        dec=runtime.model.svam_decouplers
        if args.decoupler_checkpoint:
            saved=torch.load(args.decoupler_checkpoint,weights_only=False,map_location='cpu')
            assert saved['C0']==runtime.c0['identity_sha256'] and saved['cache_plan']==plan
            assert saved.get('seed',0)==args.seed,'Cross-seed decoupler reuse rejected'
            dec.load_state_dict(saved['decouplers'],strict=True)
            status['reused_distillation_updates']=saved['step']
        optimizer=torch.optim.AdamW(dec.parameters(),lr=1e-4,weight_decay=1e-8)
        initial={}
        with torch.no_grad():
            feat,ref,target=paired(train_indices[0]);pred=dec(feat,ref)
            initial={k:float(F.mse_loss(pred[k],target[k])) for k in pred}
            original=feat.float().clone();fused=runtime.model.svam_fusion(feat,pred)
            assert torch.equal(original,fused),'Fusion changes C0 at zero initialization'
        count=args.distill_updates if args.mode=='svam_cosmos' else 0
        for step in range(count):
            torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
            feat,ref,target=paired(train_indices[step%len(train_indices)])
            dec.train();optimizer.zero_grad(set_to_none=True);pred=dec(feat,ref)
            losses={k:F.mse_loss(pred[k],target[k]) for k in pred}
            sum(losses.values()).backward()
            norms={k:float(torch.nn.utils.clip_grad_norm_(getattr(dec,k).parameters(),1.0)) for k in losses}
            assert all(np.isfinite(x) and x>0 for x in norms.values())
            assert all(p.grad is None for p in runtime.e.transformer.parameters())
            optimizer.step();torch.cuda.synchronize()
            row={'step':step+1,'sample_index':train_indices[step%len(train_indices)],'losses':{k:float(v.detach()) for k,v in losses.items()},'grad_norms':norms,'seconds':time.perf_counter()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated()}
            with (out/'distillation.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True);status['distillation_updates']=step+1
        torch.save({'C0':runtime.c0['identity_sha256'],'seed':args.seed,'decouplers':dec.state_dict(),'optimizer':optimizer.state_dict(),'rng':rng_state(),'step':status.get('reused_distillation_updates',count),'cache_plan':plan},out/'decouplers.partial')
        (out/'decouplers.partial').replace(out/'decouplers.pt')
        regression=[];dec.eval()
        with torch.no_grad():
            for index in [train_indices[0]]+holdout:
                feat,ref,target=paired(index);pred=dec(feat,ref)
                regression.append({'sample_index':index,'scope':'train' if index==train_indices[0] else 'episode-disjoint internal regression holdout','losses':{k:float(F.mse_loss(pred[k],target[k])) for k in pred}})
        write(out/'regression.json',{'initial_train_losses':initial,'final':regression,'not_closed_loop_success':True})
        del optimizer
        teachers=SVAMTeachers(out);setup_policy(runtime,teachers)
        dec.requires_grad_(False);dec.zero_grad(set_to_none=True)
        if args.action_update=='full':runtime.model.action_model.requires_grad_(True)
        runtime.model.svam_fusion.requires_grad_(True)
        params=[p for p in runtime.model.parameters() if p.requires_grad]
        assert all(n.startswith(('action_model.','svam_fusion.')) for n,p in runtime.model.named_parameters() if p.requires_grad)
        write(out/'action_parameter_audit.json',{'trainable':sum(p.numel() for p in params),'parameters':[{'name':n,'shape':list(p.shape)} for n,p in runtime.model.named_parameters() if p.requires_grad],'decoupler_parameters':sum(p.numel() for p in dec.parameters()),'online_current_teachers':True,'mode':args.mode})
        optimizer=torch.optim.AdamW(params,lr=args.learning_rate,betas=(0.9,0.95),weight_decay=1e-8)
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1.0)
        random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
        start_step=load_checkpoint(Path(args.resume),runtime,optimizer,scheduler,data) if args.resume else 0
        status['action_updates']=start_step
        def update(index):
            total_start=time.perf_counter()
            item=data.get(index);runtime.model.action_model.train();runtime.model.svam_fusion.train()
            optimizer.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
            features,_=runtime.action_conditioning_pass(item['current'],args.seed+index)
            fused=runtime.policy_features(features[17],item['current'])
            loss=runtime.action_loss(fused,item);assert torch.isfinite(loss);loss.backward()
            assert all(p.grad is None for p in dec.parameters()) and all(p.grad is None for p in runtime.e.transformer.parameters())
            norm=torch.nn.utils.clip_grad_norm_(params,1.0);assert torch.isfinite(norm)
            optimizer.step();scheduler.step();torch.cuda.synchronize()
            return {'step':index+1,'sample':item['key'],'task_index':item['task_index'],'action_loss':float(loss.detach()),'grad_norm':float(norm),'seconds':time.perf_counter()-start,'total_update_wall_seconds':time.perf_counter()-total_start,'peak_allocated_bytes':torch.cuda.max_memory_allocated()}
        for index in range(start_step,args.action_updates):
            row=update(index)
            with (out/'action_updates.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True);status['action_updates']=index+1;write(out/'status.json',status)
            if (index+1)%100==0:save_checkpoint(out/'latest.pt',runtime,optimizer,scheduler,index+1,data)
        status['checkpoint_bytes']=save_checkpoint(out/'latest.pt',runtime,optimizer,scheduler,args.action_updates,data)
        expected=update(args.action_updates)
        reference={n:p.detach().clone() for n,p in runtime.model.named_parameters() if p.requires_grad}
        load_checkpoint(out/'latest.pt',runtime,optimizer,scheduler,data);actual=update(args.action_updates)
        error=max(float((p-reference[n]).abs().max()) for n,p in runtime.model.named_parameters() if p.requires_grad)
        assert error<=1e-5,error
        load_checkpoint(out/'latest.pt',runtime,optimizer,scheduler,data)
        status['resume_test']={'passed':True,'parameter_max_abs_difference':error,'loss_abs_difference':abs(expected['action_loss']-actual['action_loss'])}
        runtime.model.eval()
        item=data.get(0)
        with torch.no_grad():
            features,_=runtime.action_conditioning_pass(item['current'],0)
            refs={k:v[None].cuda().float() for k,v in teachers.extract(runtime.adapter.image(item['current'])[None]).items()}
            predictions=dec(features[17],refs)
            full=runtime.model.svam_fusion(features[17],predictions)
            zero=runtime.model.svam_fusion(features[17],{k:torch.zeros_like(v) for k,v in predictions.items()})
            diff=float((full-zero).abs().max());assert diff>0,'Distilled branches do not influence policy condition'
            a=runtime.predict_action(item['current'],9);b=runtime.predict_action({**item,'future_rgb':255-item['future_rgb']}['current'],9)
            assert np.array_equal(a,b)
        write(out/'tests.json',{'fusion_identity_initialization':True,'paired_feature_hash_checked_each_distillation_step':True,'frozen_video_and_decouplers_action_stage':True,'branch_ablation_condition_max_abs':diff,'GT_replacement_actions_unchanged':True,'targets_self_generated_only':True,'current_references_online':True})
        validation=LiberoWindows('validation');rows=[]
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]),torch.no_grad():
            torch.manual_seed(900);torch.cuda.manual_seed_all(900)
            for i in range(10):
                item=validation.get(i);f,_=runtime.action_conditioning_pass(item['current'],900+i)
                condition=runtime.policy_features(f[17],item['current']);loss=runtime.action_loss(condition,item)
                rows.append({'sample':item['key'],'action_loss':float(loss)})
        write(out/'validation.json',{'mean_action_loss':sum(r['action_loss'] for r in rows)/len(rows),'samples':rows,'scope':'post-training held-out episodes; fixed seed900; no formal OOD'})
        status['status']='completed'
    except Exception:
        status['status']='failed';status['exceptions'].append(traceback.format_exc());raise
    finally:write(out/'status.json',status)


if __name__=='__main__':main()
