"""GPU read-only native sampling. No demonstration-action target is opened here."""
import argparse
import datetime
import gc
import os
import random
import time
import traceback
from pathlib import Path
import numpy as np
from .common import HERE, DOMAINS, gate, read, sha, write_new, array_sha, returned_robot, executed


def model_predictions(model,metadata,inputs):
    import torch
    from wrappers.models import CurrentObservation
    from v6.checkpoint import rng,restore_rng
    from v20.retry1.state_audit import exact
    from .observe import sampled_return
    if model['setting']=='velocity_memory':
        from v24.evaluation.evaluator import runtime,checked_load
    else:
        from v21.evaluation.evaluator import runtime,checked_load
    out=HERE/'outputs'/model['setting'];out.mkdir(exist_ok=False)
    rt=runtime(out,model['mode'],0,False)
    payload=checked_load(model['checkpoint'],rt)
    rt.model.eval().requires_grad_(False)
    assert rt.teacher is None and len(payload['parameters'])==336
    versions={n:p._version for n,p in rt.model.named_parameters()}
    stats=read(gate()['stats_path'])['franka']['action']
    assert rt.adapter.stats==stats
    def reset():
        rt.reference_cache.clear();random.seed(7);np.random.seed(7);torch.manual_seed(7);torch.cuda.manual_seed_all(7)
    def current(i,j):
        w=metadata[i];rgb=inputs['RGB'][i,j];proprio=inputs['proprio'][i]
        assert array_sha(rgb)==w['RGB_sha256'][DOMAINS[j]] and array_sha(proprio)==w['proprio_sha256']
        return CurrentObservation(rgb[0].copy(),rgb[1].copy(),proprio.copy(),w['instruction'])
    reset();before=rng();plain=rt.predict_action(current(0,0),metadata[0]['video_seed']);after=rng()
    reset();restore_rng(before)
    with sampled_return(rt.model.action_model) as captured:
        observed=rt.predict_action(current(0,0),metadata[0]['video_seed'])
        assert np.array_equal(plain,observed) and exact(after,rng()) and len(captured)==1
        assert np.array_equal(returned_robot(captured[0][0],stats),observed)
    raw_values=[];robot_values=[];executed_values=[];seconds=[]
    for i,w in enumerate(metadata):
        raws=[];robots=[];commands=[]
        for j,domain in enumerate(DOMAINS):
            reset();start=time.monotonic()
            with sampled_return(rt.model.action_model) as captured:
                robot=rt.predict_action(current(i,j),w['video_seed'])
            torch.cuda.synchronize();seconds.append(time.monotonic()-start)
            assert len(captured)==1 and captured[0].shape==(1,8,8)
            raw=captured[0][0];assert np.isfinite(raw).all() and np.isfinite(robot).all()
            assert np.array_equal(returned_robot(raw,stats),robot)
            assert rt.model.action_model.routing_trace==list(range(8))*4
            raws.append(raw);robots.append(robot);commands.append(executed(robot))
        raw_values.append(np.stack(raws));robot_values.append(np.stack(robots));executed_values.append(np.stack(commands))
        print(dict(setting=model['setting'],completed_windows=i+1,total=20,phase=w['phase']),flush=True)
    assert versions=={n:p._version for n,p in rt.model.named_parameters()}
    own=dict(rt.model.named_parameters())
    assert all(torch.equal(own[n].detach().cpu(),v) for n,v in payload['parameters'].items())
    assert not any(p.requires_grad or p.grad is not None for p in rt.model.parameters())
    path=out/'predictions.npz';np.savez_compressed(path,raw=np.stack(raw_values),robot=np.stack(robot_values),executed=np.stack(executed_values))
    proof=dict(passed=True,setting=model['setting'],checkpoint_sha256=model['sha256'],
        observer_physical_output_and_RNG_exact_parity=True,raw_return_reconstructs_original_robot_postprocess_exact=True,
        all_model_parameter_version_counters_unchanged=True,all336_loaded_tensors_unchanged=True,
        all_parameters_frozen_no_gradients=True,native_routing_four_times_eight=True,
        inputs_current_observation_only=True,demonstration_targets_not_decoded_or_passed_to_actor=True,optimizer_updates=0,new_rollouts=0,
        predictions=str(path.resolve()),predictions_sha256=sha(path),windows=20,samples=80,
        measured_prediction_seconds=seconds,latency_scope='Diagnostic observer includes CPU copy/synchronization; not deployment latency')
    write_new(out/'completed.json',proof)
    del rt,payload,own,versions
    gc.collect();torch.cuda.empty_cache()
    return proof


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check-only',action='store_true');args=parser.parse_args()
    plan=gate(require_inputs=True)
    if args.check_only:print('Frozen20 x3models x4domains CPU admission and source identities passed');return
    import torch
    from v21.resource import allocation
    allocation();torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    status=dict(state='running',GPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],completed_models=[],new_rollouts=0,optimizer_updates=0)
    path=HERE/'outputs/status.json';assert not path.exists()
    def status_write():path.write_text(__import__('json').dumps(status,indent=2)+'\n')
    status_write()
    try:
        metadata=read(HERE/'evidence/input_metadata.json')
        with np.load(HERE/'evidence/current_inputs.npz',allow_pickle=False) as data:
            inputs={k:data[k].copy() for k in data.files}
        for model in plan['models']:
            result=model_predictions(model,metadata,inputs);status['completed_models'].append(result['setting']);status_write()
        gate(require_inputs=True);status['state']='completed_GPU_predictions_CPU_admission_pending'
    except Exception:
        status.update(state='failed',error=traceback.format_exc());raise
    finally:status_write()


if __name__=='__main__':main()
