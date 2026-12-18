"""Reuse canonical simulator, normalization, replanning and strict trial guards."""
from argparse import ArgumentParser
import json,multiprocessing,os,time,traceback
from pathlib import Path
import numpy as np
import torch
from v33.common import ROOT,SHARED,allocation,write,sha,digest,now
from v33.evaluate import render_server
from v3.evaluate import run_trial
from v34.evaluate_repair import Policy,install
from v34.evaluation_claim import claim
from v80_native7500_evaluation.evaluate import validate_result
from v86_stable_input_fit.core import build,plan as training_plan
from v84_head_fit.checkpoint import load
from v6.data import Windows
from v6.readout import tensor_digest

BASE=ROOT/'alignment/v87_clean_control'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v87_clean_control'


def checked_plan():
    p=json.loads((BASE/'plan.json').read_text());assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    for c in p['cases']:assert sha(c['canonical_start_reference'])==c['canonical_reference_sha256']
    return p


def restore(out,p):
    tp=training_plan();assert tp['identity_sha256']==p['training_plan_sha256']
    condition=p['model']['arm'];model=p['model'];assert sha(model['checkpoint'])==model['sha256']
    rt,opt,_=build(out,condition,tp);del opt
    x=load(model['checkpoint'],rt,tp,opt=None);assert x['step']==512;restored=len(x['parameters']);del x
    assert rt.teacher is None
    current=Windows('validation').get(0)['current'];rt.model.eval()
    a=rt.predict_action(current,7)
    # Only train-time supervision heads are removed. Predictive states and the
    # complete trained native action head remain in the deployed policy.
    assert hasattr(rt.model,'state_heads');del rt.model.state_heads
    rt.model.eval().requires_grad_(False)
    seen=[];handles=[]
    for j in range(8):
        def observe(module,args,kwargs,index=j):
            memory=kwargs['encoder_hidden_states'];assert tuple(memory.shape)==(1,32,2048)
            seen.append(index)
        handles.append(rt.model.action_model.native.model.transformer_blocks[2*j].register_forward_pre_hook(observe,with_kwargs=True))
    b=rt.predict_action(current,7)
    assert np.array_equal(a,b) and a.shape==(8,7) and np.isfinite(a).all()
    assert seen==list(range(8))*4
    # The observer is read-only and consumes no RNG. It stays attached to check
    # that actual policy calls continue to read the trained32 memory interface.
    contract=dict(checkpoint_sha256=model['sha256'],checkpoint_step=512,condition=condition,
        exact_restored_trainable_tensors=restored,full_actor_parameters=163548680,
        original_BF16_sampler_and_normalization=True,teacher_and_loss_heads_removed=True,
        physical_actions_before_after_loss_head_removal_exact=True,actual8readers_4steps_verified=True,
        future_noisy_positions_in_video_forward=True,predictive_state_and_projection_retained=True,
        inference_input='current RGB/wrist/proprio/instruction only; no true future',online_teacher=False)
    write(Path(out)/'inference_contract.json',contract)
    return rt,contract


def main():
    parser=ArgumentParser();parser.add_argument('--shard',type=int,choices=[0,1],required=True);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    p=checked_plan();allocation();torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    from v34 import safe_storage
    safe_storage.BASE=BASE;capacity=safe_storage.storage_check(p['reserved_video_growth_bytes'])
    selected=p['cases'][10*args.shard:10*(args.shard+1)];assert len(selected)==10 and all(c['suite']=='clean' for c in selected)
    condition=p['model']['arm'];model=p['model']
    with claim(BASE,condition,args.shard):
        out=BASE/'evaluation'/('shard'+str(args.shard));out.mkdir(parents=True,exist_ok=True)
        status_path=out/'status.json';old=json.loads(status_path.read_text()) if status_path.exists() else None
        assert old is None or (args.resume and old['status']!='completed' and old['plan_sha256']==p['identity_sha256'])
        if old:write(out/'status_history'/(str(time.time_ns())+'.json'),old)
        status=dict(status='running',GPU_job=os.environ['SLURM_JOB_ID'],shard=args.shard,plan_sha256=p['identity_sha256'],
                    condition=condition,checkpoint_sha256=model['sha256'],completed_trials=0,planned_trials=10,results=[],capacity=capacity,
                    role='20-case previously exposed clean LIBERO10 development; not Plus or v3 final')
        write(status_path,status);started=time.monotonic()
        try:
            runtime,contract=restore(out,p);status['inference_contract']=contract
            policy=Policy(runtime,condition);install()
            from isolated_render import test_ipc_equivalence
            ipc=test_ipc_equivalence(policy,out);policy.latencies.clear();policy.reset()
            assert policy.calls==0 and not runtime.reference_cache
            status['IPC']=ipc
            context=multiprocessing.get_context('spawn');directory=ASSETS/'rollouts'/'clean';directory.mkdir(parents=True,exist_ok=True)
            parent,child=context.Pipe();process=context.Process(target=render_server,args=(child,'clean',str(directory),runtime.mode));process.start();child.close()
            try:
                for case in selected:
                    destination=directory/case['case_id'];destination.mkdir(exist_ok=True)
                    metadata=destination/'metadata.json';result=json.loads(metadata.read_text()) if metadata.exists() else None
                    if result is not None and result.get('status')=='completed':
                        assert args.resume
                        trial=validate_result(destination,result,case,model,p)
                    else:
                        assert not any(destination.iterdir()),'Archive incomplete infrastructure evidence before an explicit recovery; never overwrite a trial'
                        trial=dict(arm=condition,case_id=case['case_id'],spec=case['spec'],checkpoint_sha256=model['sha256'],
                                   protocol_sha256=p['identity_sha256'],started_job_id=os.environ['SLURM_JOB_ID'],started_utc=now())
                        write(destination/'trial_contract.json',trial);policy.dest=destination;policy.case_id=case['case_id']
                        result=run_trial(policy,process,parent,case['spec'],destination)
                        validate_result(destination,result,case,model,p)
                    result.update(v87_completed=True,case_id=case['case_id'],task_index=case['task_index'],category='Clean',suite='clean',
                                  arm=condition,checkpoint_sha256=model['sha256'],protocol_sha256=p['identity_sha256'],
                                  job_id=trial['started_job_id'],source='v87 full-head512 prelocked20case clean development')
                    write(metadata,result)
                    status['results'].append(dict(case_id=case['case_id'],metadata=str(metadata),success=result['success'],steps=result['steps']))
                    status['completed_trials']+=1;write(status_path,status)
                    print(json.dumps(dict(case=case['case_id'],success=result['success'],steps=result['steps'])),flush=True)
            finally:
                if process.is_alive():parent.send(('stop',));process.join(5)
                if process.is_alive():process.terminate();process.join(5)
                parent.close()
            assert status['completed_trials']==10;checked_plan()
            status.update(status='completed',peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),chunk_latencies=policy.latencies,
                          no_training_updates=True,no_OOD_rollouts=True)
        except Exception:
            status.update(status='infrastructure_error',success=None,error=traceback.format_exc(),no_policy_failure_imputed=True);raise
        finally:
            status.update(finished_utc=now(),elapsed_seconds=time.monotonic()-started);write(status_path,status)

if __name__=='__main__':main()
