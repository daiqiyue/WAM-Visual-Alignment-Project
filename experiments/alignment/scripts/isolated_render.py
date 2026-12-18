"""Fresh simulator process per trial; immutable policy remains in parent GPU process."""
import hashlib
import json
import multiprocessing
from pathlib import Path
import time
import traceback

import numpy as np


class RemotePolicy:
    def __init__(self,connection,name,replan_steps):self.connection=connection;self.name=name;self.replan_steps=replan_steps
    def action(self,current,seed):
        self.connection.send(('action',current,seed))
        kind,result=self.connection.recv();assert kind=='action_result',kind
        return result


def echo_current(connection,current):
    connection.send(('action',current,7));kind,value=connection.recv();assert kind=='action_result'
    connection.send(('result',value));connection.close()


def simulator_worker(connection,name,replan_steps,suite,spec,dest,kwargs):
    try:
        import torch
        torch.set_num_threads(8)
        from bind_egl_cuda import bind_egl_to_current_cuda
        bind_egl_to_current_cuda(Path(dest)/'worker_binding')
        proxy=RemotePolicy(connection,name,replan_steps)
        if suite=='clean':
            from run_diagnostic import rollout
            result=rollout(proxy,spec,dest,**kwargs)
        else:
            from evaluate_plus import run
            result=run(proxy,spec,dest,**kwargs)
        connection.send(('result',result))
    except Exception:connection.send(('error',traceback.format_exc()))
    finally:connection.close()


def serve(process,connection,policy,trace_path=None,timeout=180):
    last_progress=time.monotonic();calls=0
    try:
        while True:
            if connection.poll(.25):
                message=connection.recv();kind=message[0]
                if kind=='action':
                    current,seed=message[1:]
                    assert policy.calls==calls,'Parent policy call counter did not reset for this trial'
                    value=policy.action(current,seed)
                    assert np.isfinite(value).all(),'Policy returned a nonfinite action'
                    if trace_path:
                        with Path(trace_path).open('a') as f:f.write(json.dumps({'chunk_index':calls,'policy_calls_before':calls,'seed_base':seed,'video_noise_seed':seed+calls,'action_noise_seed':seed+calls+1,'shape':list(value.shape),'all_finite':True,'action_sha256':hashlib.sha256(value.tobytes()).hexdigest(),'first_action':value[0].tolist()})+'\n')
                    connection.send(('action_result',value));calls+=1;last_progress=time.monotonic()
                elif kind=='result':return message[1]
                elif kind=='error':raise RuntimeError('Simulator worker exception:\n'+message[1])
                else:raise RuntimeError('Unexpected worker message '+str(kind))
            if not process.is_alive():raise RuntimeError(f'Simulator worker exited {process.exitcode} without a result')
            if time.monotonic()-last_progress>timeout:raise TimeoutError(f'No simulator progress for{timeout}s; no policy success/failure imputed')
    finally:
        connection.close();process.join(3)
        if process.is_alive():process.terminate();process.join(3)
        if process.is_alive():process.kill();process.join(3)


def test_ipc_equivalence(policy,out):
    import torch
    from src.data import LiberoWindows
    current=LiberoWindows('train').get(0)['current']
    prior_calls=policy.calls;prior_latency=len(policy.latencies)
    cpu_rng=torch.get_rng_state();gpu_rng=torch.cuda.get_rng_state_all();np_rng=np.random.get_state()
    context=multiprocessing.get_context('spawn');parent,child=context.Pipe()
    process=context.Process(target=echo_current,args=(child,current));policy.calls=0;process.start();child.close()
    remote=serve(process,parent,policy)
    policy.calls=0;direct=policy.action(current,7)
    assert np.array_equal(remote,direct),'IPC changes matched-current, matched-noise physical actions'
    policy.calls=prior_calls;del policy.latencies[prior_latency:]
    torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state_all(gpu_rng);np.random.set_state(np_rng)
    report={'passed':True,'bitwise_equal_physical_actions':True,'shape':list(direct.shape),'source':'training current observation, no formal image or future teacher',
            'action_sha256':hashlib.sha256(direct.tobytes()).hexdigest(),'policy_weights_and_core_code_unchanged':True}
    (Path(out)/'IPC_action_equivalence.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def install(evaluator,suite,out,proof):
    original_loader=evaluator.load_policy
    def loader(*args,**kwargs):
        policy=original_loader(*args,**kwargs)
        assert hasattr(policy,'runtime'),'Isolation recovery is tested on the common current-only RuntimePolicy'
        proof['IPC_equivalence']=test_ipc_equivalence(policy,out)
        return policy
    evaluator.load_policy=loader
    def run(policy,spec,dest,**kwargs):
        import torch
        # Clean resets outside rollout; original Plus resets inside run(). The
        # worker sees a proxy, so reproduce the parent-policy reset explicitly.
        policy.calls=0
        seed=kwargs.get('initialization_seed',7) if suite=='clean' else spec['policy_seed']
        np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        context=multiprocessing.get_context('spawn');parent,child=context.Pipe()
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        process=context.Process(target=simulator_worker,args=(child,policy.name,policy.replan_steps,suite,spec,dest,kwargs));process.start();child.close()
        try:
            result=serve(process,parent,policy,trace_path=Path(dest)/'actor_action_trace.jsonl')
        except Exception:
            failure={'status':'infrastructure_error','success':None,'exception':traceback.format_exc(),'no_policy_outcome_imputed':True,'isolated_renderer':True}
            (Path(dest)/'isolated_worker_error.json').write_text(json.dumps(failure,indent=2)+'\n');raise
        torch.cuda.synchronize()
        key='peak_allocated_vram_bytes' if suite=='clean' else 'peak_allocated_bytes'
        result['simulator_worker_cuda_allocator_peak_bytes']=result.get(key)
        result[key]=torch.cuda.max_memory_allocated();result['isolated_renderer']=True
        result['actor_peak_reserved_vram_bytes']=torch.cuda.max_memory_reserved()
        result['policy_seed_reset_each_trial']=True
        result['neural_peak_measured_in_actor_process']=True
        (Path(dest)/'metadata.json').write_text(json.dumps(result,indent=2)+'\n')
        return result
    if suite=='clean':evaluator.rollout=run
    else:evaluator.run=run
    proof['rendering_layout']='same locked policy in parent; fresh spawned simulator process per remaining trial; IPC overhead is in trial wall time, not neural-only chunk timer'
