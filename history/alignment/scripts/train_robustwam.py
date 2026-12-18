"""Independent C0 Robust-WAM smoke/optimization, with a frozen future-only teacher."""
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
from src.robustwam import install_queries
from src.future_teacher import FutureCLSTeacher
from train_baseline import write,save_checkpoint,load_checkpoint,pilot_moved_to_parallel_job,record_sources
from stage_robot import stage_robot


def alignment(runtime,target):
    query=runtime.model.robust_queries.latest
    assert query is not None and query.shape[1:]==(8,2560)
    prediction=runtime.model.robust_alignment_head(query.float())
    return (1-F.cosine_similarity(prediction,target.expand(prediction.shape[0],-1,-1),dim=-1)).mean()


def main():
    p=argparse.ArgumentParser();p.add_argument('--updates',type=int,default=2);p.add_argument('--run-label',default='v2_smoke');p.add_argument('--resume');p.add_argument('--seed',type=int,default=0);args=p.parse_args()
    if pilot_moved_to_parallel_job('robustwam_cosmos',args.run_label):return
    out=ROOT/'alignment/outputs/robustwam_cosmos'/f'seed{args.seed}'/args.run_label;out.mkdir(parents=True,exist_ok=True)
    record_sources(out)
    status={'status':'running','job_id':os.environ.get('SLURM_JOB_ID'),'seed':args.seed,'updates_completed':0,'C0_independent':True,'action_update':'lora','learning_rate':1e-5,'alignment_weight':.1,'exceptions':[]};write(out/'status.json',status)
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    try:
        status['node_local_staging']=stage_robot()
        runtime=CosmosRuntime(out,'robustwam_cosmos',action_update='lora',seed=args.seed)
        data=LiberoWindows('train');item=data.get(0)
        identity=runtime.audit_action_lora_identity(item['current']);queries=install_queries(runtime)
        teacher=FutureCLSTeacher(data.manifest['identity_sha256']);target=teacher.targets(item)
        params=[p for p in runtime.model.parameters() if p.requires_grad]
        for n,param in runtime.model.named_parameters():
            if param.requires_grad:assert 'lora_' in n or n.startswith(('robust_queries.','robust_alignment_head.'))
        write(out/'method_parameter_audit.json',{'trainable':sum(p.numel() for p in params),'names':[n for n,p in runtime.model.named_parameters() if p.requires_grad],'teacher':teacher.identity})
        runtime.model.eval()
        first=runtime.predict_action(item['current'],81)
        changed={**item,'future_rgb':255-item['future_rgb']}
        repeated=runtime.predict_action(changed['current'],81);assert np.array_equal(first,repeated)
        mapping=queries.metadata.copy();assert mapping['query_positions']==[1,1,3,3,5,5,7,7] and mapping['original_length']==9 and mapping['extended_length']==17
        queries.enabled=False;without=runtime.predict_action(item['current'],81);queries.enabled=True
        assert not np.array_equal(first,without),'Queries do not affect actions'
        runtime.model.action_model.train();runtime.e.transformer.train();runtime.model.zero_grad(set_to_none=True)
        f,_=runtime.action_conditioning_pass(item['current'],81);action_loss=runtime.action_loss(f[17],item)
        align=alignment(runtime,target)
        assert float((align-alignment(runtime,-target)).abs())>1e-8,'Alignment ignores teacher targets'
        align.backward()
        assert queries.embedding.grad is not None and float(queries.embedding.grad.norm())>0
        assert all(p.grad is None for p in runtime.model.action_model.action_decoder.parameters())
        assert any('lora_' in n and p.grad is not None and float(p.grad.norm())>0 for n,p in runtime.e.transformer.named_parameters())
        runtime.model.zero_grad(set_to_none=True)
        f,_=runtime.action_conditioning_pass(item['current'],81);runtime.action_loss(f[17],item).backward()
        assert float(queries.embedding.grad.norm())>0 and all(p.grad is None for p in runtime.model.robust_alignment_head.parameters())
        runtime.model.zero_grad(set_to_none=True)
        write(out/'tests.json',{**identity,'positions':mapping,'GT_replacement_actions_unchanged':True,'query_ablation_action_max_abs':float(np.max(np.abs(first-without))),
                              'alignment_reaches_queries_and_video_LoRA':True,'action_loss_reaches_queries_not_supervision_head':True,
                              'teacher_frozen':True,'alignment_weight_zero_still_has_queries':True})
        optimizer=torch.optim.AdamW(params,lr=1e-5,betas=(.9,.95),weight_decay=1e-8);scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1)
        random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
        step=load_checkpoint(Path(args.resume),runtime,optimizer,scheduler,data) if args.resume else 0
        def update(index):
            total_start=time.perf_counter()
            item=data.get(index);target=teacher.targets(item)
            runtime.model.action_model.train();runtime.e.transformer.train();optimizer.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
            f,mapping=runtime.action_conditioning_pass(item['current'],args.seed+index)
            action=runtime.action_loss(f[17],item);align=alignment(runtime,target)
            loss=action+.1*align;assert torch.isfinite(loss);loss.backward()
            video=runtime.video_training_pass(item['current'],item['future_rgb'],args.seed+10000+index);assert torch.isfinite(video);video.backward()
            norm=torch.nn.utils.clip_grad_norm_(params,1);assert torch.isfinite(norm)
            assert queries.embedding.grad is not None and float(queries.embedding.grad.norm())>0
            assert all(p.grad is None for p in teacher.model.parameters())
            optimizer.step();scheduler.step();torch.cuda.synchronize()
            return {'step':index+1,'sample':item['key'],'task_index':item['task_index'],'action_loss':float(action.detach()),'video_loss':float(video.detach()),'alignment_loss':float(align.detach()),'grad_norm':float(norm),'seconds':time.perf_counter()-start,'total_update_wall_seconds':time.perf_counter()-total_start,'peak_allocated_bytes':torch.cuda.max_memory_allocated()}
        for index in range(step,args.updates):
            row=update(index)
            with (out/'updates.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True);status['updates_completed']=index+1;write(out/'status.json',status)
            if (index+1)%100==0:save_checkpoint(out/'latest.pt',runtime,optimizer,scheduler,index+1,data)
        status['checkpoint_bytes']=save_checkpoint(out/'latest.pt',runtime,optimizer,scheduler,args.updates,data)
        expected=update(args.updates);reference={n:p.detach().clone() for n,p in runtime.model.named_parameters() if p.requires_grad}
        load_checkpoint(out/'latest.pt',runtime,optimizer,scheduler,data);actual=update(args.updates)
        error=max(float((p-reference[n]).abs().max()) for n,p in runtime.model.named_parameters() if p.requires_grad);assert error<=1e-5,error
        load_checkpoint(out/'latest.pt',runtime,optimizer,scheduler,data)
        status['resume_test']={'passed':True,'parameter_max_abs_difference':error,'loss_abs_difference':abs(expected['action_loss']-actual['action_loss'])}
        runtime.model.eval();validation=LiberoWindows('validation');rows=[]
        validation_cpu_rng=torch.get_rng_state();validation_cuda_rng=torch.cuda.get_rng_state_all()
        torch.manual_seed(900);torch.cuda.manual_seed_all(900)
        with torch.no_grad():
            for i in range(10):
                item=validation.get(i);f,_=runtime.action_conditioning_pass(item['current'],900+i);loss=runtime.action_loss(f[17],item);rows.append({'sample':item['key'],'action_loss':float(loss)})
        torch.set_rng_state(validation_cpu_rng);torch.cuda.set_rng_state_all(validation_cuda_rng)
        write(out/'validation.json',{'mean_action_loss':sum(r['action_loss'] for r in rows)/len(rows),'samples':rows,'scope':'post-training held-out episodes; not formal OOD'})
        status['status']='completed'
    except Exception:
        status['status']='failed';status['exceptions'].append(traceback.format_exc());raise
    finally:write(out/'status.json',status)


if __name__=='__main__':main()
