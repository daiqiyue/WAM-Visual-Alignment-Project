"""Full fresh-head fitting on clean cached C0 features, not an alignment run."""
import argparse
import io
import json
import os
from pathlib import Path
import random
import subprocess
import time
import traceback
import numpy as np
import torch

from v33.common import allocation,now,sha,write
from v34 import safe_storage
from v34.evaluation_claim import claim
from v34.verify_training import same_values
from v6.checkpoint import rng
from v6.data import Windows
from v67_arps.utils import fingerprint,snapshot
from v84_head_fit.checkpoint import payload,cpu_copy,load as load_raw
from v92_checkpoint_io.checkpoint import save,load
from v94_parallel_predictive_evaluation.atomic_scan_recovery.scan import used_bytes
from v107_action_key_main.common import ASSETS as MAIN_ASSETS,plan as main_plan
from v107_action_key_main.helpers import seconds
from .common import BASE,ASSETS,plan,storage_snapshot_lock
from .runtime import Runtime,build_caches
from .training import update,validate,coverage


def state(rt,opt):
    return dict(parameters={n:q.detach().cpu().clone() for n,q in rt.model.named_parameters()},
                optimizer=cpu_copy(opt.state_dict()),rng=cpu_copy(rng()))


def status(phase,step,**extra):
    write(BASE/'status.json',dict(status='running',phase=phase,step=step,
          GPU_job=os.environ['SLURM_JOB_ID'],**extra))
    print('FRESH_HEAD_PROGRESS',phase,step,flush=True)


def validation(rt,cache,p,out,step):
    status('full142_offline_validation',step)
    result=validate(rt,cache,p);path=out/f'validation_full_{step:05d}.json';write(path,result)
    return dict(step=step,path=str(path),sha256=sha(path),mean_action_loss=result['mean_action_loss'],
                windows=result['windows'],episodes=result['episodes'])


def checkpoint(rt,opt,p,out,step,used,cache,*,full,role):
    status('checkpoint_save_restore',step,role=role)
    safe_storage.BASE=BASE
    old=main_plan()
    with storage_snapshot_lock():
        remaining_main=max(0,old['all_new_reservation_bytes']-used_bytes(MAIN_ASSETS))
        remaining_own=max(0,p['storage_reservation_bytes']-used_bytes(ASSETS))
        safe_storage.storage_check(remaining_main+remaining_own)
        receipt=save(out/f'head_{step:05d}_{role}.pt.gz',rt,opt,step,coverage(cache,used,step,p),p,include_optimizer=full)
    expected=state(rt,opt) if full else fingerprint(rt.model)
    item=cache[0]
    rt.model.eval()
    values={k:v[None].cuda() for k,v in item['features'].items()}
    pose=item['state'][None].cuda()
    def sample():
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(81);torch.cuda.manual_seed_all(81)
            with torch.autocast('cuda',dtype=torch.bfloat16):return rt.model.predict_action(values,pose).float().cpu().numpy()
    before=sample()
    def physical():
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(81);torch.cuda.manual_seed_all(81)
            return rt.predict_action(rt.restore_current,81)
    before_physical=physical()
    with torch.no_grad():next(rt.model.parameters()).add_(.01)
    if full:next(iter(opt.state.values()))['exp_avg'].add_(.01)
    torch.rand(3,device='cuda')
    load(receipt,rt,p,opt if full else None)
    assert same_values(expected,state(rt,opt)) if full else expected==fingerprint(rt.model)
    after=sample();assert np.array_equal(before,after)
    after_physical=physical();assert np.array_equal(before_physical,after_physical)
    record=dict(step=step,role=role,receipt=receipt,parameter_sha256=fingerprint(rt.model),
        restore=dict(parameters_exact=True,optimizer_RNG_exact=full,normalized_actions_exact=True,physical_actions_exact=True),
        optimizer_exact_resume_available=full)
    write(out/f'head_{step:05d}_{role}_receipt.json',record)
    return record


def qualification(rt,opt,train_cache,val_cache,p,out):
    rows=[];used=set();queries=[];memories=[];positions=[];handles=[]
    native=rt.model.native.dispatch.native
    for index in range(8):
        attn=native.model.transformer_blocks[2*index].attn1
        handles.append(attn.to_q.register_forward_pre_hook(lambda module,args,i=index:queries.append((i,tuple(args[0].shape)))))
        handles.append(attn.to_k.register_forward_pre_hook(lambda module,args,i=index:memories.append((i,tuple(args[0].shape)))))
    handles.append(native.position_embedding.register_forward_pre_hook(lambda module,args:positions.append(args[0].tolist())))
    try:
        for index in range(16):
            row=update(rt,train_cache,index,opt,p);rows.append(row);used.update(row['batch_cache_indices'])
            with (out/'updates.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
    finally:
        for handle in handles:handle.remove()
    assert {i for i,_ in queries}==set(range(8)) and all(shape[1]==9 for _,shape in queries)
    assert {i for i,_ in memories}==set(range(8)) and all(shape[1]==2352 for _,shape in memories)
    assert positions and all(value==list(range(8)) for value in positions)
    assert all(q.grad is None and not q.requires_grad for q in rt.encoder.model.parameters())
    blob=io.BytesIO();torch.save(payload(rt,opt,16,coverage(train_cache,used,16,p),p,True),blob)
    blob.seek(0);raw_sha=sha_bytes(blob.getvalue())
    first=update(rt,train_cache,16,opt,p);expected=state(rt,opt)
    blob.seek(0);load_raw(blob,rt,p,opt)
    second=update(rt,train_cache,16,opt,p)
    assert first==second and same_values(expected,state(rt,opt))
    blob.seek(0);load_raw(blob,rt,p,opt);del expected
    q=dict(status='completed_actual_C0_fresh_head16_GPU_qualification',retained_updates=16,
        rolled_back_extra_update_calls=2,FP32_parameters_optimizer_RNG_nextupdate_exact=True,
        query_tokens=9,action_positions=list(range(8)),actual8readers_memory_tokens=2352,
        frozen_C0_gradients_absent=True,checkpoint_transport='RAM serialization only; no discarded duplicate on Shared',
        RAM_checkpoint_raw_sha256=raw_sha,trained_parameters=sum(q.numel() for q in rt.model.parameters()),
        actual_feature_cache_windows=len(train_cache),actual_training_coverage=coverage(train_cache,used,16,p),
        clean_rollouts=0,OOD_rollouts=0)
    write(out/'qualification16.json',q)
    return rows,used,q


def sha_bytes(value):
    import hashlib
    return hashlib.sha256(value).hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resume',help='Exact prior own resource_yield.json only')
    args=parser.parse_args()
    resources=allocation();p=plan();job=os.environ['SLURM_JOB_ID']
    deadline=time.monotonic()+seconds(resources['TimeLimit'])-seconds(resources['RunTime'])
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    with claim(BASE,'fresh_head',0):
        assert not (BASE/'GPU_completed.json').exists()
        out=ASSETS/('GPU_'+job);out.mkdir(parents=True,exist_ok=False);snapshot(out,p)
        status('fresh_C0_and_new_head_loading',0)
        rt=Runtime(out/'runtime',p);initial=fingerprint(rt.model)
        assert initial==p['initial_head_sha256']
        train,val=Windows('train'),Windows('validation')
        training,validation_cache,cache_manifest=build_caches(rt,train,val,p,status)
        rt.restore_current=val.get(p['validation_indices'][0])['current']
        write(out/'feature_cache_manifest.json',cache_manifest)
        opt=torch.optim.AdamW(rt.model.parameters(),lr=p['learning_rate'],betas=(.9,.95),weight_decay=1e-8)
        points=[];history=[str(out)];guards=0;qualification_record=None
        if args.resume:
            source=Path(args.resume).resolve();assert source.is_relative_to(ASSETS.resolve())
            previous=json.loads(source.read_text())
            assert previous['status']=='resource_yielded_fresh_head_not_completed' and previous['plan_sha256']==p['identity_sha256']
            raw=subprocess.check_output(['sacct','-j',previous['GPU_job'],'-X','-nP','-o','JobIDRaw,State'],text=True)
            terminal=[line.split('|') for line in raw.splitlines() if line.split('|')[0]==previous['GPU_job']]
            assert len(terminal)==1 and terminal[0][1] in ['COMPLETED','FAILED','TIMEOUT','CANCELLED','NODE_FAIL','OUT_OF_MEMORY','PREEMPTED']
            assert cache_manifest['train_sha256']==previous['cache']['train_sha256']
            assert cache_manifest['validation_sha256']==previous['cache']['validation_sha256']
            saved=load(previous['checkpoint']['receipt'],rt,p,opt);start=saved['step']
            used=set(saved['coverage']['used_cache_indices']);del saved
            points=previous['validation_points'];history=previous['source_run_directories']+[str(out)]
            guards=previous['resource_guard_checkpoints'];qualification_record=previous['qualification16']
        else:
            points.append(validation(rt,validation_cache,p,out,0))
            status('actual_C0_full_head16_smoke',0)
            rows,used,qualification_record=qualification(rt,opt,training,validation_cache,p,out)
            start=16
        for index in range(start,p['updates']):
            began=time.perf_counter();torch.cuda.reset_peak_memory_stats()
            row=update(rt,training,index,opt,p);used.update(row['batch_cache_indices'])
            row.update(seconds=time.perf_counter()-began,peak_allocated_bytes=torch.cuda.max_memory_allocated())
            with (out/'updates.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
            step=index+1
            if step%100==0:status('head_training',step)
            if step in p['validation_steps']:points.append(validation(rt,validation_cache,p,out,step))
            if step<p['updates'] and deadline-time.monotonic()<p['walltime_guard_seconds']:
                assert guards==0,'Only one full resume state is inside this reserved storage budget'
                cp=checkpoint(rt,opt,p,out,step,used,training,full=True,role='resource_resume')
                result=dict(status='resource_yielded_fresh_head_not_completed',utc=now(),GPU_job=job,
                    plan_sha256=p['identity_sha256'],checkpoint=cp,step=step,cache=cache_manifest,
                    validation_points=points,source_run_directories=history,resource_guard_checkpoints=1,
                    qualification16=qualification_record,new_rollouts=0)
                write(out/'resource_yield.json',result);write(BASE/'resource_yield.json',result)
                status('resource_yield_not_completed',step);return
        assert used==set(range(len(training))) and len({training[i]['episode_index'] for i in used})==308
        assert all(not q.requires_grad and q.grad is None for q in rt.encoder.model.parameters())
        # Predeclared final-only exploratory readout; never choose using rollout outcomes.
        final=checkpoint(rt,opt,p,out,p['updates'],used,training,full=guards==0,role='final20000')
        actual=coverage(training,used,p['updates'],p)
        assert fingerprint(rt.model)!=initial
        result=dict(status='completed_fresh_head20000_GPU_pending_CPU',utc=now(),GPU_job=job,
            plan_sha256=p['identity_sha256'],updates=p['updates'],head_contract=rt.model.contract(),
            initial_head_sha256=initial,final_head_sha256=fingerprint(rt.model),checkpoint=final,
            cache=cache_manifest,coverage=actual,validation_points=points,source_run_directories=history,
            resource_guard_checkpoints=guards,qualification16=qualification_record,resources=resources,
            frozen_C0_encoder=True,video_loss='Not trained in this explicitly frozen-encoder readout baseline',
            visual_alignment_loss=None,online_teacher=False,checkpoint_selection='Fixed final20000 before any quality result; exploratory readout baseline, not formal best-checkpoint comparison',
            prior_methods_comparison='Different head architecture/data exposure/freeze scope; no single-loss causal claim',
            original_AGRA_SVAM_integration='not yet run',new_rollouts=0,clean_success=None,OOD_success=None)
        plan();write(out/'completed.json',result)
        write(BASE/'GPU_completed.json',dict(status=result['status'],result=str(out/'completed.json'),sha256=sha(out/'completed.json')))
        status('GPU_completed_CPU_pending',p['updates'])


if __name__=='__main__':
    try:main()
    except Exception:
        write(BASE/('failed_'+os.environ.get('SLURM_JOB_ID','unknown')+'.json'),
            dict(status='failed',utc=now(),GPU_job=os.environ.get('SLURM_JOB_ID'),error=traceback.format_exc(),not_completed_model=True,new_rollouts=0))
        raise
