"""Common clean simulator evaluation, preserving the original rollout protocol."""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback

import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'alignment'))
sys.path.insert(0,str(ROOT/'phase1/scripts'))
from src.runtime import CosmosRuntime
from src.svam import Decouplers,QueryFusion
from src.teachers import SVAMTeachers
from src.robustwam import install_queries
from stage_robot import stage_robot
from train_svam import setup_policy
from run_diagnostic import rollout
from wrappers.models import DiT4DiT
from simulator_logging import prepare_simulator_logging


class RuntimePolicy:
    replan_steps=8
    def __init__(self,runtime,name):self.runtime=runtime;self.name=name;self.calls=0;self.latencies=[]
    def action(self,current,seed):
        torch.cuda.synchronize();start=time.perf_counter()
        result=self.runtime.predict_action(current,seed+self.calls)
        torch.cuda.synchronize();self.latencies.append(time.perf_counter()-start);self.calls+=1
        return result


class TimedReleasedPolicy:
    """Measure the native call without changing its inputs or RNG consumption."""
    def __init__(self,adapter):
        self.adapter=adapter;self.name=adapter.name;self.replan_steps=adapter.replan_steps;self.latencies=[]
    def action(self,current,seed):
        torch.cuda.synchronize();start=time.perf_counter()
        result=self.adapter.action(current,seed)
        torch.cuda.synchronize();self.latencies.append(time.perf_counter()-start)
        return result


def load_policy(mode,out,run_label=None,seed=0,selection_lock=None):
    stage_robot()
    if mode=='released':return TimedReleasedPolicy(DiT4DiT(out))
    state=None
    if mode not in ['C0_interface','C0_lora_interface']:
        source=ROOT/'alignment/outputs'/mode/f'seed{seed}'
        if selection_lock:
            from select_checkpoints import verify_selected_checkpoint
            source=verify_selected_checkpoint(selection_lock,mode,seed)
            run_label=None
        if run_label:source=source/run_label
        elif not selection_lock and mode in ['continued_baseline','frozen_video_baseline']:source=source/'optimization100'
        status=json.loads((source/'status.json').read_text());assert status['status']=='completed',status
        state=torch.load(source/'latest.pt',weights_only=False,map_location='cpu')
    action_update=state.get('action_update','full') if state else ('lora' if mode=='C0_lora_interface' else 'full')
    runtime=CosmosRuntime(out,mode,action_update=action_update,seed=seed)
    if state is not None:
        assert state['C0']==runtime.c0['identity_sha256'] and state['mode']==mode
        assert state.get('seed',0)==seed
        assert state['data_hash']==json.loads((ROOT/'alignment/data_manifest.json').read_text())['identity_sha256']
        if mode.startswith('svam_'):
            runtime.model.svam_decouplers=Decouplers().cuda()
            runtime.model.svam_fusion=QueryFusion().cuda()
        if mode=='robustwam_cosmos':install_queries(runtime,supervision=False)
        own=dict(runtime.model.named_parameters())
        expected={n for n,p in own.items() if p.requires_grad or n.startswith('svam_decouplers.')}
        loaded={n:v for n,v in state['changed_parameters'].items() if not ((mode=='robustwam_cosmos' and n.startswith('robust_alignment_head.')) or (mode=='agra_cosmos' and n.startswith('agra_projector.')))}
        assert expected==set(loaded)
        with torch.no_grad():
            for name,value in loaded.items():own[name].copy_(value.to(own[name].device))
        if mode.startswith('svam_'):setup_policy(runtime,SVAMTeachers(out))
        del state
    if mode=='continued_baseline':
        # Audit video parameters specifically; action LoRA is not evidence of a
        # gradient reaching the policy-used video representation.
        from src.data import LiberoWindows
        item=LiberoWindows('train').get(0)
        runtime.model.action_model.train();runtime.e.transformer.train();runtime.model.zero_grad(set_to_none=True)
        features,_=runtime.action_conditioning_pass(item['current'],81)
        runtime.action_loss(features[17],item).backward()
        reached={n:float(p.grad.float().norm()) for n,p in runtime.e.transformer.named_parameters() if 'lora_' in n and p.grad is not None and float(p.grad.float().norm())>0}
        assert reached,'Action-only loss does not reach video LoRA'
        (out/'action_only_video_gradient_audit.json').write_text(json.dumps({'mode':mode,'seed':seed,'video_parameters_only':reached,'no_optimizer_update':True},indent=2)+'\n')
        runtime.model.zero_grad(set_to_none=True)
    runtime.model.eval().requires_grad_(False)
    if mode=='robustwam_cosmos':
        assert hasattr(runtime.model,'robust_queries') and not hasattr(runtime.model,'robust_alignment_head')
        (out/'inference_modules.json').write_text(json.dumps({'queries_retained':True,'teacher_loaded':False,'supervision_head_loaded':False,'GT_future_accepted':False},indent=2)+'\n')
    if mode=='agra_cosmos':
        assert not hasattr(runtime.model,'agra_projector') and not hasattr(runtime.model,'robust_queries')
        (out/'inference_modules.json').write_text(json.dumps({'video_LoRA_retained':True,'teacher_loaded':False,'projector_loaded':False,'action_readout_layer':17,'GT_future_accepted':False},indent=2)+'\n')
    return RuntimePolicy(runtime,mode)


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',required=True);p.add_argument('--limit',type=int,default=10);p.add_argument('--run-label');p.add_argument('--seed',type=int,default=0);p.add_argument('--selection-lock');p.add_argument('--formal',action='store_true');args=p.parse_args()
    assert not args.formal or args.selection_lock,'Formal evaluation requires a frozen validation-only selection'
    if args.formal:
        from select_checkpoints import read_selection_lock
        read_selection_lock(args.selection_lock)
    out=ROOT/'alignment/outputs/evaluation'/args.mode
    if args.run_label:out=out/args.run_label
    if args.formal:out=ROOT/'alignment/outputs/evaluation'/args.mode/f'seed{args.seed}'/'formal_v2'
    out=out/'clean';out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((ROOT/'alignment/evaluation_manifest.json').read_text())
    if args.formal:manifest=json.loads((ROOT/'alignment/formal_protocol.json').read_text())
    status={'status':'running','mode':args.mode,'suite':'original LIBERO-10','scope':'one init state per task; subset of clean trials',
            'job_id':os.environ.get('SLURM_JOB_ID'),'manifest_identity':manifest['identity_sha256'],
            'training_seed':args.seed,'formal':args.formal,'planned':min(args.limit,len(manifest['clean'])),'completed':0,'successes':0,'infrastructure_errors':0,'results':[]}
    def save():(out/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    save();torch.set_num_threads(8);load_start=time.perf_counter()
    try:policy=load_policy(args.mode,out,args.run_label,args.seed,args.selection_lock)
    except Exception:
        status['status']='failed_before_rollout';status['exception']=traceback.format_exc();save();raise
    torch.cuda.synchronize();status['policy_load_setup_seconds']=time.perf_counter()-load_start;save()
    if isinstance(policy,RuntimePolicy):
        from src.data import LiberoWindows
        validation=LiberoWindows('validation');rows=[]
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]),torch.no_grad():
            torch.manual_seed(900);torch.cuda.manual_seed_all(900)
            for i in range(10):
                item=validation.get(i)
                f,_=policy.runtime.action_conditioning_pass(item['current'],900+i)
                condition=policy.runtime.policy_features(f[17],item['current'])
                rows.append({'sample':item['key'],'action_loss':float(policy.runtime.action_loss(condition,item))})
        (out/'post_training_validation.json').write_text(json.dumps({'mean_action_loss':sum(r['action_loss'] for r in rows)/len(rows),'samples':rows,'scope':'post-training held-out episodes; released C0 may have seen these; not OOD selection'},indent=2)+'\n')
    prepare_simulator_logging(out)
    for i,spec in enumerate(manifest['clean'][:args.limit]):
        path=ROOT/'phase1/vendor/LIBERO/libero/libero/bddl_files/libero_10'/(spec['base_task_name']+'.bddl')
        instruction=re.search(r'\(:language\s+(.*?)\)',path.read_text()).group(1)
        dest=out/f'task{i:02d}';dest.mkdir(exist_ok=True)
        if isinstance(policy,RuntimePolicy):policy.calls=0
        try:
            result=rollout(policy,instruction,dest,initialization_seed=spec['policy_seed'],init_state_id=spec['init_state_id'],record_video=not args.formal or i==0)
            status['completed']+=1;status['successes']+=int(result['success'])
        except Exception:
            status['infrastructure_errors']+=1
            result={'status':'error','success':None,'exception':traceback.format_exc()}
        status['results'].append({'base_task_name':spec['base_task_name'],**result});save()
        print(json.dumps({'task':i,'status':result['status'],'success':result['success']}),flush=True)
    if hasattr(policy,'latencies') and policy.latencies:
        import numpy as np
        a=np.asarray(policy.latencies)
        status['policy_chunk_latency_seconds']={'mean':float(a.mean()),'median':float(np.median(a)),'p95':float(np.quantile(a,.95)),'count':len(a),'includes_current_reference_encoders':args.mode.startswith('svam_'),'includes_first_prompt_encoding':not isinstance(policy,RuntimePolicy),'prompt_cache':'populated by prior offline validation' if isinstance(policy,RuntimePolicy) else 'native implementation; encoding cost included'}
    if isinstance(policy,RuntimePolicy):
        status['policy_noise_rule']='current-only video seed=7+replan_index; independent action noise seed=8+replan_index'
    else:status['policy_noise_rule']='released native RNG consumption, seed 7 at rollout start; separate release reference'
    status['status']='completed' if status['infrastructure_errors']==0 else 'completed_with_infrastructure_errors'
    save()


if __name__=='__main__':main()
