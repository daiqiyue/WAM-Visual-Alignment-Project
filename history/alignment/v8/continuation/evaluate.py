"""Fixed4000-step v8 development evaluation using the verified native contract.

Only the output namespace and existing v8 runtime binding differ from v7.
No formal cases, teacher inputs, sampling changes or policy training occur here.
"""
import argparse
import gc
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import time
import traceback
import numpy as np
import torch
from v6.runtime import ROOT,write
from v8.evaluate import runtime as Runtime
BASE=Path(__file__).resolve().parent
from v6.checkpoint import load
from v3.evaluate import Policy as NativePolicy, run_trial
from v3.formal_render import render_server

PLAN=BASE/'evidence/control4000_plan.json'

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def sha_file(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):value.update(chunk)
    return value.hexdigest()

def verify_plan():
    plan=json.loads(PLAN.read_text())
    assert digest({k:v for k,v in plan.items() if k!='identity_sha256'})==plan['identity_sha256']
    for relative,sha in plan['sources'].items():
        assert sha_file(ROOT/relative)==sha, 'Evaluator or policy source changed: '+relative
    return plan

class Policy(NativePolicy):
    def __init__(self,runtime):
        super().__init__(runtime);self.dest=None
    def action(self,current,seed):
        if self.calls==0 and self.dest is not None:
            write(self.dest/'first_input.json',dict(
                image_sha256=hashlib.sha256(current.image.tobytes()).hexdigest(),
                wrist_sha256=hashlib.sha256(current.wrist_image.tobytes()).hexdigest(),
                proprio_sha256=hashlib.sha256(current.proprio.tobytes()).hexdigest(),
                instruction=current.instruction))
        return super().action(current,seed)

def shared_suite(out,suite):
    config=json.loads((ROOT/'alignment/v6/storage.json').read_text())
    destination=Path(config['assets_root'])/'generated_data'/out.relative_to(ROOT)/suite
    destination.mkdir(parents=True,exist_ok=True)
    path=out/suite
    if path.is_symlink():assert path.resolve()==destination
    else:
        assert not path.exists();path.symlink_to(destination,target_is_directory=True)
    return path

def evaluate_model(plan,model,args):
    mode=model['mode'];out=BASE/'outputs/control4000_attempt0'/mode/'seed0'
    out.mkdir(parents=True,exist_ok=True)
    contract=dict(plan=plan['identity_sha256'],model=model,sources=plan['sources'])
    old=json.loads((out/'status.json').read_text()) if (out/'status.json').exists() else None
    assert old is None or (args.resume and old['contract']==contract),'Explicit identical resume is required'
    if old:
        history=out/'status_history';history.mkdir(exist_ok=True)
        write(history/f'{time.time_ns()}.json',old)
    status=dict(status='running',contract=contract,mode=mode,training_seed=0,
                checkpoint_step=model['step'],role='new exposed-development pilot evaluation; not v3 final or full LIBERO-Plus',
                planned_trials=plan['trials_per_model'],completed_trials=0,job_id=os.environ['SLURM_JOB_ID'],results=[])
    write(out/'status.json',status);runtime=None;started=time.monotonic()
    try:
        assert sha_file(model['checkpoint'])==model['sha256']
        runtime=Runtime(out,mode,seed=0,inference=True)
        payload=load(model['checkpoint'],runtime)
        assert payload['step']==model['step']
        del payload
        assert runtime.teacher is None, 'A supervised teacher cannot run in control inference'
        if hasattr(runtime.model,'alignment_projector'):delattr(runtime.model,'alignment_projector')
        runtime.model.eval().requires_grad_(False)
        policy=Policy(runtime)
        status['GPU']=torch.cuda.get_device_name();assert 'H100' in status['GPU']
        from isolated_render import test_ipc_equivalence
        # This is a new policy interface; verify transport without a simulator trial.
        test_ipc_equivalence(policy,out);policy.latencies.clear()
        torch.cuda.reset_peak_memory_stats()
        context=multiprocessing.get_context('spawn')
        for suite in sorted({case['suite'] for case in plan['cases']}):
            folder=shared_suite(out,suite)
            selected=[s for s in plan['cases'] if s['suite']==suite]
            parent,child=context.Pipe()
            process=context.Process(target=render_server,args=(child,suite,str(folder),mode))
            process.start();child.close()
            try:
                for spec in selected:
                    dest=folder/spec['case_id'];dest.mkdir(parents=True,exist_ok=True)
                    metadata=dest/'metadata.json'
                    if metadata.exists() and json.loads(metadata.read_text()).get('status')=='completed':
                        result=json.loads(metadata.read_text())
                        assert args.resume and result['v6_contract']==digest(contract)
                    else:
                        if any(dest.iterdir()):
                            archive=dest.with_name(dest.name+'_incomplete_'+str(time.time_ns()))
                            dest.rename(archive);dest.mkdir()
                        policy.dest=dest
                        result=run_trial(policy,process,parent,spec['spec'],dest)
                        result.update(v6_contract=digest(contract),mode=mode,case_id=spec['case_id'],
                                      task_index=spec['task_index'],base_task_name=spec['spec']['base_task_name'],
                                      suite_v6=suite,category=spec.get('category','Clean'),
                                      checkpoint_sha256=model['sha256'],source='v8 continued4000 exposed development',
                                      job_id=os.environ['SLURM_JOB_ID'])
                        write(metadata,result)
                    assert result['status']=='completed' and result['reset_and_all_chunk_seeds_verified']
                    trace=[json.loads(line) for line in (dest/'action_trace.jsonl').read_text().splitlines()]
                    assert len(trace)==(result['steps']+7)//8
                    assert all(row['chunk']==i and row['counter_before']==i and row['video_seed']==7+i and row['action_seed']==8+i for i,row in enumerate(trace))
                    reset=json.loads((dest/'reset.json').read_text())
                    assert reset['counter']==0 and reset['reference_cache_entries_after']==0
                    assert (dest/'first_input.json').exists() and (dest/'initial_sim_state.npy').exists()
                    status['completed_trials']+=1
                    status['results'].append(dict(case_id=spec['case_id'],metadata=str(metadata),
                                                 success=result['success'],steps=result['steps']))
                    write(out/'status.json',status)
                    print(json.dumps(dict(mode=mode,completed=status['completed_trials'],case=spec['case_id'],
                                          success=result['success'],steps=result['steps'])),flush=True)
            finally:
                if process.is_alive():parent.send(('stop',));process.join(5)
                if process.is_alive():process.terminate();process.join(5)
                parent.close()
        status.update(status='completed',segment_seconds=time.monotonic()-started,
                      parent_policy_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      neural_chunk_latency_seconds=dict(median=float(np.median(policy.latencies)) if policy.latencies else None,
                          count=len(policy.latencies),scope='resident policy, excludes renderer/IPC/model loading; includes first prompt encode'))
        assert status['completed_trials']==plan['trials_per_model']
        verify_plan()
    except Exception:
        status.update(status='infrastructure_error',error=traceback.format_exc(),segment_seconds=time.monotonic()-started)
        raise
    finally:
        write(out/'status.json',status)
        del runtime;gc.collect();torch.cuda.empty_cache()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    plan=verify_plan()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    for model in plan['models']:
        gc.collect();torch.cuda.empty_cache();evaluate_model(plan,model,args)

if __name__=='__main__':main()
