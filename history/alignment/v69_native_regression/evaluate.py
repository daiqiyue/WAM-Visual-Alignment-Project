import argparse,json,multiprocessing,os,shutil,time,traceback
from pathlib import Path
import torch
from v3.evaluate import run_trial
from v33.evaluate import render_server
from v6.data import Windows
from v6.readout import tensor_digest
from v34 import safe_storage
from v34.evaluate_repair import Policy,install
from v34.evaluation_claim import claim
from v67_arps.evaluate import validate_result
from .common import BASE,ASSETS,ROOT,allocation,plan,now,sha,write
from .inference import restore,qualification


class RegressionPolicy(Policy):
    def action(self,current,seed):
        value=super().action(current,seed)
        assert self.runtime.model.action_model.routing_trace==list(range(8))*4
        return value


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--shard',type=int,choices=range(4),required=True);parser.add_argument('--resume',action='store_true');a=parser.parse_args()
    p=plan();allocation();safe_storage.BASE=BASE;safe_storage.storage_check(500000000)
    model=p['model'];assert sha(model['checkpoint'])==model['sha256']
    selected=p['cases'][5*a.shard:5*(a.shard+1)];assert len(selected)==5
    arm='native_restore'
    with claim(BASE,arm,a.shard):
        out=BASE/'evaluation'/arm/f'shard{a.shard}';out.mkdir(parents=True,exist_ok=True)
        status_path=out/'status.json'
        if status_path.exists():
            assert a.resume
            old=json.loads(status_path.read_text());assert old['status']!='completed'
            write(out/'status_history'/f'{time.time_ns()}.json',old)
        status=dict(status='running',utc=now(),job_id=os.environ['SLURM_JOB_ID'],shard=a.shard,
            checkpoint_sha256=model['sha256'],protocol_sha256=p['identity_sha256'],planned_trials=5,completed_trials=0,results=[],new_training_updates=0)
        write(status_path,status);started=time.monotonic()
        try:
            torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
            for rel,h in p['sources'].items():
                source=ROOT/rel;target=out/'source_snapshot'/rel;target.parent.mkdir(parents=True,exist_ok=True)
                if target.exists():assert sha(target)==h
                elif source.resolve().is_relative_to(ASSETS.parents[2].resolve()):target.symlink_to(source.resolve())
                else:shutil.copyfile(source,target)
            runtime,contract=restore(out,model)
            checked=qualification(runtime,Windows('validation').get(0)['current']);write(out/'qualification.json',checked)
            native_before=tensor_digest(runtime.model.action_model.native)
            policy=RegressionPolicy(runtime,arm);install()
            from isolated_render import test_ipc_equivalence
            test_ipc_equivalence(policy,out);policy.latencies.clear()
            torch.cuda.reset_peak_memory_stats()
            directory=ASSETS/'rollouts'/arm/'clean';directory.mkdir(parents=True,exist_ok=True)
            context=multiprocessing.get_context('spawn');parent,child=context.Pipe()
            process=context.Process(target=render_server,args=(child,'clean',str(directory),runtime.mode));process.start();child.close()
            try:
                for case in selected:
                    safe_storage.storage_check(50000000)
                    dest=directory/case['case_id'];dest.mkdir(exist_ok=True)
                    metadata=dest/'metadata.json';result=json.loads(metadata.read_text()) if metadata.exists() else None
                    if result is not None and result.get('status')=='completed':
                        assert a.resume
                        trial_contract=validate_result(dest,result,case,model,p)
                    else:
                        if any(dest.iterdir()):
                            assert a.resume
                            dest.rename(dest.with_name(dest.name+'_infrastructure_'+str(time.time_ns())));dest.mkdir()
                        trial_contract=dict(arm=arm,case_id=case['case_id'],spec=case['spec'],checkpoint_sha256=model['sha256'],protocol_sha256=p['identity_sha256'],started_job_id=os.environ['SLURM_JOB_ID'],started_utc=now())
                        write(dest/'trial_contract.json',trial_contract)
                        policy.dest,policy.case_id=dest,case['case_id'];offset=len(policy.latencies)
                        result=run_trial(policy,process,parent,case['spec'],dest)
                        validate_result(dest,result,case,model,p)
                        write(dest/'policy_timing.json',dict(seconds=policy.latencies[offset:],online_teacher=False,scope='complete native-memory policy; excludes renderer and IPC'))
                    result.update(v69_completed=True,arm=arm,case_id=case['case_id'],task_index=case['task_index'],category='Clean',suite='clean',
                        checkpoint_sha256=model['sha256'],protocol_sha256=p['identity_sha256'],source='new v69 zero-update native-memory diagnostic clean development',job_id=trial_contract['started_job_id'],training_updates_added=0)
                    write(metadata,result);status['results'].append(dict(case_id=case['case_id'],success=result['success'],steps=result['steps'],metadata=str(metadata)))
                    status['completed_trials']+=1;write(status_path,status);print(json.dumps(status['results'][-1]),flush=True)
            finally:
                if process.is_alive():parent.send(('stop',));process.join(5)
                if process.is_alive():process.terminate();process.join(5)
                parent.close()
            assert status['completed_trials']==5 and tensor_digest(runtime.model.action_model.native)==native_before
            plan();status.update(status='completed',native_weights_unchanged=True,inference_contract=contract,peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),online_teacher=False)
        except Exception:
            status.update(status='infrastructure_error',error=traceback.format_exc(),no_policy_failure_imputed=True);raise
        finally:
            status.update(finished_utc=now(),elapsed_seconds=time.monotonic()-started);write(status_path,status)


if __name__=='__main__':main()
