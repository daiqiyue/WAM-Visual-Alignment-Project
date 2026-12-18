"""Independent C0 AGRA with attached block-8/17 hooks on the actual policy pass."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'alignment'))
from src.runtime import CosmosRuntime
from src.data import LiberoWindows
from src.agra import PatchProjector,RealPatchTeacher
from train_baseline import write,save_checkpoint,load_checkpoint,pilot_moved_to_parallel_job,record_sources
from stage_robot import stage_robot


def align_loss(runtime,features,target):
    prediction=runtime.model.agra_projector(features[8])
    assert prediction.shape==target.shape==(1,784,768)
    return -F.cosine_similarity(prediction,target,dim=-1,eps=1e-6).mean()


def main():
    p=argparse.ArgumentParser();p.add_argument('--updates',type=int,default=2);p.add_argument('--run-label',default='v2_smoke');p.add_argument('--resume');p.add_argument('--seed',type=int,default=0);p.add_argument('--alignment-weight',type=float,default=.1);args=p.parse_args()
    if pilot_moved_to_parallel_job('agra_cosmos',args.run_label):return
    out=ROOT/'alignment/outputs/agra_cosmos'/f'seed{args.seed}'/args.run_label;out.mkdir(parents=True,exist_ok=True)
    record_sources(out)
    status={'status':'running','job_id':os.environ.get('SLURM_JOB_ID'),'seed':args.seed,'C0_independent':True,'updates_completed':0,'action_update':'lora','learning_rate':1e-5,'alignment_weight':args.alignment_weight,'exceptions':[]};write(out/'status.json',status)
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    try:
        status['node_local_staging']=stage_robot()
        runtime=CosmosRuntime(out,'agra_cosmos',action_update='lora',seed=args.seed)
        assert not hasattr(runtime.model,'svam_decouplers') and not hasattr(runtime.model,'robust_queries')
        data=LiberoWindows('train');item=data.get(0);identity=runtime.audit_action_lora_identity(item['current'])
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(400+args.seed);torch.cuda.manual_seed(400+args.seed);runtime.model.agra_projector=PatchProjector().cuda()
        teacher=RealPatchTeacher(data.manifest['identity_sha256'],out);target=teacher.targets(item,data)
        params=[p for p in runtime.model.parameters() if p.requires_grad]
        for n,p0 in runtime.model.named_parameters():
            if p0.requires_grad:assert 'lora_' in n or n.startswith('agra_projector.')
        write(out/'method_parameter_audit.json',{'trainable':sum(p0.numel() for p0 in params),'names':[n for n,p0 in runtime.model.named_parameters() if p0.requires_grad],'teacher':teacher.identity})
        runtime.model.eval()
        with torch.no_grad():
            initial,mapping=runtime.action_conditioning_pass(item['current'],81,layers=(8,17));initial17=initial[17].clone()
            a=runtime.predict_action(item['current'],81);b=runtime.predict_action({**item,'future_rgb':255-item['future_rgb']}['current'],81)
            assert np.array_equal(a,b)
        mapping.update({'alignment_hook':'post transformer_blocks[8], zero based','action_readout_hook':'post transformer_blocks[17], same forward',
                        'teacher_real_RGB_offsets':[0,2],'teacher_patch_grid_per_view':[32,32],'teacher_interpolation':'bilinear 32x32 -> 14x14 separately per camera',
                        'teacher_token_layout':'T=2,H=14,W=28, external left and wrist right; raster flatten',
                        'valid_token_count':784,'teacher_future_only_in_loss':True})
        write(out/'mapping.json',mapping)
        runtime.e.transformer.train();runtime.model.zero_grad(set_to_none=True)
        f,_=runtime.action_conditioning_pass(item['current'],81,layers=(8,17));loss=align_loss(runtime,f,target)
        assert float((loss-align_loss(runtime,f,-target)).abs())>1e-8
        loss.backward()
        reached=[(n,p0) for n,p0 in runtime.e.transformer.named_parameters() if 'lora_B' in n and p0.grad is not None and float(p0.grad.norm())>0]
        assert reached,'AGRA alignment cannot update the video representation used by the policy'
        assert all(p0.grad is None for p0 in teacher.model.parameters())
        assert all(p0.grad is None for p0 in runtime.model.action_model.parameters())
        name,probe=max(reached,key=lambda row:float(row[1].grad.norm()))
        saved=probe.detach().clone();direction=probe.grad.detach()/probe.grad.detach().abs().max()
        runtime.model.eval()
        with torch.no_grad():
            probe.add_(direction*.1)
            altered,_=runtime.action_conditioning_pass(item['current'],81,layers=(8,17));effect=float((altered[17]-initial17).abs().max())
            altered_action=runtime.predict_action(item['current'],81)
            probe.copy_(saved)
        assert effect>0,'Aligned upstream adapter does not affect the actual action-readout layer'
        action_effect=float(np.max(np.abs(altered_action-a)));assert action_effect>0,'Video adapter intervention cannot influence policy actions'
        runtime.model.zero_grad(set_to_none=True)
        write(out/'tests.json',{**identity,'GT_replacement_actions_unchanged':True,'alignment_only_video_LoRA_gradient_parameters':[n for n,_ in reached],
                              'teacher_and_action_parameters_have_no_alignment_only_gradient':True,
                              'intervention_parameter':name,'intervention_max_delta':.1,'action_readout_layer17_intervention_max_abs':effect,'action_intervention_max_abs':action_effect,
                              'alignment_on_actual_action_conditioning_pass':True})
        optimizer=torch.optim.AdamW(params,lr=1e-5,betas=(.9,.95),weight_decay=1e-8);scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1)
        random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
        step=load_checkpoint(Path(args.resume),runtime,optimizer,scheduler,data) if args.resume else 0
        def update(index):
            total_start=time.perf_counter()
            item=data.get(index);target=teacher.targets(item,data)
            runtime.model.action_model.train();runtime.e.transformer.train();runtime.model.agra_projector.train();optimizer.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
            f,_=runtime.action_conditioning_pass(item['current'],args.seed+index,layers=(8,17))
            action=runtime.action_loss(f[17],item);alignment=align_loss(runtime,f,target)
            total=action+args.alignment_weight*alignment;assert torch.isfinite(total);total.backward()
            video=runtime.video_training_pass(item['current'],item['future_rgb'],args.seed+index+10000);assert torch.isfinite(video);video.backward()
            norm=torch.nn.utils.clip_grad_norm_(params,1);assert torch.isfinite(norm)
            assert all(p0.grad is None for p0 in teacher.model.parameters())
            optimizer.step();scheduler.step();torch.cuda.synchronize()
            return {'step':index+1,'sample':item['key'],'task_index':item['task_index'],'action_loss':float(action.detach()),'video_loss':float(video.detach()),'alignment_loss':float(alignment.detach()),'grad_norm':float(norm),'seconds':time.perf_counter()-start,'total_update_wall_seconds':time.perf_counter()-total_start,'peak_allocated_bytes':torch.cuda.max_memory_allocated()}
        for index in range(step,args.updates):
            row=update(index)
            with (out/'updates.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True);status['updates_completed']=index+1;write(out/'status.json',status)
            if (index+1)%100==0:save_checkpoint(out/'latest.pt',runtime,optimizer,scheduler,index+1,data)
        status['checkpoint_bytes']=save_checkpoint(out/'latest.pt',runtime,optimizer,scheduler,args.updates,data)
        expected=update(args.updates);reference={n:p0.detach().clone() for n,p0 in runtime.model.named_parameters() if p0.requires_grad}
        load_checkpoint(out/'latest.pt',runtime,optimizer,scheduler,data);actual=update(args.updates)
        error=max(float((p0-reference[n]).abs().max()) for n,p0 in runtime.model.named_parameters() if p0.requires_grad);assert error<=1e-5,error
        load_checkpoint(out/'latest.pt',runtime,optimizer,scheduler,data)
        status['resume_test']={'passed':True,'parameter_max_abs_difference':error,'loss_abs_difference':abs(expected['action_loss']-actual['action_loss'])}
        runtime.model.eval()
        with torch.no_grad():
            final,_=runtime.action_conditioning_pass(data.get(0)['current'],81,layers=(8,17))
            status['actual_policy_readout_change_from_C0_max_abs']=float((final[17]-initial17).abs().max())
            assert status['actual_policy_readout_change_from_C0_max_abs']>0
            original_projector=runtime.model.agra_projector;del runtime.model.agra_projector
            without_projector=runtime.predict_action(data.get(0)['current'],81)
            runtime.model.agra_projector=original_projector;with_projector=runtime.predict_action(data.get(0)['current'],81)
            assert np.array_equal(without_projector,with_projector)
        status['discarding_supervision_projector_preserves_actions']=True
        validation=LiberoWindows('validation');rows=[]
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]),torch.no_grad():
            torch.manual_seed(900);torch.cuda.manual_seed_all(900)
            for i in range(10):
                item=validation.get(i);f,_=runtime.action_conditioning_pass(item['current'],900+i);loss=runtime.action_loss(f[17],item);rows.append({'sample':item['key'],'action_loss':float(loss)})
        write(out/'validation.json',{'mean_action_loss':sum(r['action_loss'] for r in rows)/len(rows),'samples':rows,'scope':'post-training held-out episodes, fixed seed900; no formal OOD'})
        status['status']='completed'
    except Exception:
        status['status']='failed';status['exceptions'].append(traceback.format_exc());raise
    finally:write(out/'status.json',status)


if __name__=='__main__':main()
