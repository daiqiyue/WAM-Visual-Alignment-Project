"""Reuse actual native simulator protocol; new artifacts and attribution only."""
from argparse import ArgumentParser
import json,multiprocessing,os,time,traceback
import torch
from v33.common import allocation,write,now
from v33.evaluate import render_server
from v3.evaluate import run_trial
from v34.evaluate_repair import install
from v34.evaluation_claim import claim
from v80_native7500_evaluation.evaluate import validate_result
from v94_parallel_predictive_evaluation.reset_probe import run as reset_probe
from .common import BASE,ASSETS,checked_plan
from .inference import ARMS,restore
from .policy import Policy
from .budget import Budget


def main():
    parser=ArgumentParser();parser.add_argument('--arm',choices=ARMS,required=True)
    parser.add_argument('--shard',type=int,choices=range(7),required=True);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    execution,protocol=checked_plan();allocation()
    admission=json.loads((BASE/'capacity_admission.json').read_text())
    assert admission['passed'] and admission['execution_plan_sha256']==execution['identity_sha256']
    if args.shard:
        gate=json.loads((BASE/'OOD_admission.json').read_text())
        assert gate['approved_after_clean_review'] and gate['execution_plan_sha256']==execution['identity_sha256']
    cases=protocol['cases'][20*args.shard:20*(args.shard+1)]
    assert len(cases)==20
    if args.shard==0:assert all(c['suite']=='clean' for c in cases)
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    ASSETS.mkdir(parents=True,exist_ok=True);budget=Budget(BASE,ASSETS,limit=execution['clean_asset_limit_bytes'] if args.shard==0 else execution['own_asset_limit_bytes'],per_case=execution['per_case_reservation_bytes'],max_active=execution['max_active_trials'])
    with claim(BASE,args.arm,args.shard):
        out=BASE/'evaluation'/args.arm/f'shard{args.shard}';out.mkdir(parents=True,exist_ok=True);status_path=out/'status.json'
        if status_path.exists():
            old=json.loads(status_path.read_text());assert args.resume and old['status']!='completed'
            assert old['execution_plan_sha256']==execution['identity_sha256'];write(out/'status_history'/f'{time.time_ns()}.json',old)
        status=dict(status='running',GPU_job=os.environ['SLURM_JOB_ID'],arm=args.arm,shard=args.shard,
            execution_plan_sha256=execution['identity_sha256'],protocol_sha256=protocol['identity_sha256'],
            planned_trials=20,completed_trials=0,results=[],family='v112_fresh_multilayer_final20000',scope=protocol['scope'])
        write(status_path,status);started=time.monotonic()
        try:
            status['renderer_probe']=reset_probe(ASSETS/'reset_probes'/args.arm/('GPU_'+os.environ['SLURM_JOB_ID']),protocol)
            deployment=ASSETS/'deployment_checks'/args.arm/f'shard{args.shard}'/('GPU_'+os.environ['SLURM_JOB_ID'])
            runtime,contract,model=restore(deployment,args.arm)
            write(out/'inference_contract.json',contract)
            status['inference_contract']=contract;status['checkpoint_sha256']=model['sha256']
            policy=Policy(runtime,args.arm);install()
            from isolated_render import test_ipc_equivalence
            ipc=deployment/'IPC';ipc.mkdir(parents=True,exist_ok=True)
            status['IPC']=test_ipc_equivalence(policy,ipc);policy.latencies.clear();policy.reset()
            assert policy.calls==0 and not runtime.reference_cache
            write(status_path,status);torch.cuda.reset_peak_memory_stats();context=multiprocessing.get_context('spawn')
            for suite in sorted({c['suite'] for c in cases}):
                folder=ASSETS/'rollouts'/args.arm/suite;folder.mkdir(parents=True,exist_ok=True)
                parent,child=context.Pipe();process=context.Process(target=render_server,args=(child,suite,str(folder),runtime.mode))
                process.start();child.close()
                try:
                    for case in [c for c in cases if c['suite']==suite]:
                        dest=folder/case['case_id'];dest.mkdir(exist_ok=True);metadata=dest/'metadata.json'
                        result=json.loads(metadata.read_text()) if metadata.exists() else None
                        if result is not None and result.get('status')=='completed':
                            assert args.resume
                            trial=validate_result(dest,result,case,model,protocol)
                            if not (dest/'policy_timing.json').exists():
                                write(dest/'policy_timing.json',dict(available=False,seconds=None,
                                    reason='valid_outcome_recovered_before_timing_commit',online_teacher=False))
                        else:
                            assert not any(dest.iterdir()),'Preserve incomplete attempt; explicit process/lease audit before recovery'
                            trial=dict(arm=args.arm,case_id=case['case_id'],spec=case['spec'],checkpoint_sha256=model['sha256'],checkpoint_step=model['step'],
                                protocol_sha256=protocol['identity_sha256'],evaluation_family='v112_fresh_multilayer_final20000',
                                started_job_id=os.environ['SLURM_JOB_ID'],started_utc=now())
                            with budget.trial(args.arm+'_'+case['case_id']):
                                write(dest/'trial_contract.json',trial);policy.dest,policy.case_id=dest,case['case_id'];offset=len(policy.latencies)
                                result=run_trial(policy,process,parent,case['spec'],dest)
                                validate_result(dest,result,case,model,protocol)
                            write(dest/'policy_timing.json',dict(available=True,seconds=policy.latencies[offset:],online_teacher=False,
                                    scope='Complete resident policy, excludes renderer/IPC/stage; fresh fully trained head, frozen C0, no teacher or learned32 branch'))
                        assert trial['evaluation_family']=='v112_fresh_multilayer_final20000'
                        result.update(v112_completed=True,evaluation_family='v112_fresh_multilayer_final20000',arm=args.arm,case_id=case['case_id'],
                            task_index=case['task_index'],category=case['category'],suite=suite,checkpoint_sha256=model['sha256'],checkpoint_step=model['step'],full_training_budget_steps=20000,
                            protocol_sha256=protocol['identity_sha256'],source='v112 fresh multilayer final20000 development, not formal/fullPlus',job_id=trial['started_job_id'])
                        write(metadata,result)
                        status['results'].append(dict(case_id=case['case_id'],metadata=str(metadata),success=result['success'],steps=result['steps']))
                        status['completed_trials']+=1;write(status_path,status)
                        print(json.dumps(dict(arm=args.arm,case=case['case_id'],success=result['success'],steps=result['steps'])),flush=True)
                finally:
                    if process.is_alive():
                        try:parent.send(('stop',))
                        except (BrokenPipeError,EOFError):pass
                        process.join(5)
                    if process.is_alive():process.terminate();process.join(5)
                    parent.close()
            assert status['completed_trials']==20;checked_plan()
            status.update(status='completed',peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),
                chunk_latency_seconds=policy.latencies,optimizer_updates=0,online_teacher=False)
        except Exception:
            status.update(status='infrastructure_error',error=traceback.format_exc(),no_policy_failure_imputed=True);raise
        finally:
            status.update(finished_utc=now(),elapsed_seconds=time.monotonic()-started);write(status_path,status)


if __name__=='__main__':main()
