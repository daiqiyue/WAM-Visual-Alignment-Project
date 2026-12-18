"""Real GPU sampling/IPC/reset proof.16-step probes never admit7500 evaluation."""
import argparse,gc,json,os
import numpy as np
import torch
from v6.data import Windows
from v6.readout import tensor_digest
from v34.evaluate_repair import Policy,install
from .common import BASE,ARMS,binding,load_plan,allocation,sha,write,now
from .inference import restore

def check_model(arm,model,out):
    assert sha(model['checkpoint'])==model['sha256']
    assert not out.exists();out.mkdir(parents=True)
    runtime,contract=restore(out,arm,model['checkpoint'],model['step'])
    assert runtime.teacher is None and not hasattr(runtime.model,'anchor_readout')
    assert not hasattr(runtime,'validation_teacher')
    initial=tensor_digest(runtime.model.action_model)
    current=Windows('validation').get(0)['current']
    a=runtime.predict_action(current,7);b=runtime.predict_action(current,7)
    assert a.shape==(8,7) and np.array_equal(a,b) and np.isfinite(a).all()
    assert runtime.model.action_model.routing_trace==list(range(8))*4
    policy=Policy(runtime,arm);install()
    from isolated_render import test_ipc_equivalence
    ipc=test_ipc_equivalence(policy,out);policy.reset()
    assert policy.calls==0 and not runtime.reference_cache
    assert tensor_digest(runtime.model.action_model)==initial
    result=dict(status='completed',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],arm=arm,
        checkpoint_step=model['step'],checkpoint_sha256=model['sha256'],contract=contract,
        physical_actions_exact_repeat=True,eight_readers_four_steps=True,IPC=ipc,
        counter_cache_RNG_reset=True,all_action_weights_unchanged=True,new_rollouts=0,new_training_updates=0)
    del policy,runtime;gc.collect();torch.cuda.empty_cache()
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--probe16',action='store_true');parser.add_argument('--arm',choices=ARMS);args=parser.parse_args()
    allocation();torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    from v34 import safe_storage
    safe_storage.BASE=BASE;safe_storage.storage_check(100_000_000)
    if args.probe16:
        assert args.arm is None;p=binding('probe16_plan.json');results={}
        from v68_interface_audit import capture_clean
        from .common import ASSETS
        capture_clean.BASE=BASE/'renderer_clean';capture_clean.ASSETS=ASSETS
        capture_clean.main()
        for arm in ARMS:
            model=p['models'][arm];assert model['step']==16
            results[arm]=check_model(arm,model,BASE/'probe16_attempt0'/arm)
        write(BASE/'probe16_completed.json',dict(status='completed',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],
            plan_sha256=p['identity_sha256'],arms=results,new_rollouts=0,new_training_updates=0,
            clean_render_start_checks=10,policy_actions_for_render_checks=0,
            admits_7500_evaluation=False))
    else:
        assert args.arm;p=load_plan();model=p['models'][args.arm];assert model['step']==7500
        result=check_model(args.arm,model,BASE/'deployment7500'/args.arm)
        result['evaluation_plan_sha256']=p['identity_sha256']
        write(BASE/f'deployment_verified_{args.arm}.json',result)
if __name__=='__main__':main()
