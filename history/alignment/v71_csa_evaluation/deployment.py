import json,os
import numpy as np
import torch
from v6.data import Windows
from v34.evaluate_repair import Policy,install
from v6.readout import tensor_digest
from .evaluate import BASE,load_plan
from v33.common import allocation,sha,write,now
from .inference import restore


def main():
    allocation();torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=load_plan();model=p['models']['csa_attention'];assert sha(model['checkpoint'])==model['sha256']
    out=BASE/'deployment20k';assert not out.exists();out.mkdir(parents=True)
    runtime,contract=restore(out,'csa_attention',model['checkpoint'],model['step'])
    assert runtime.teacher is None and runtime.csa_teacher is None and not hasattr(runtime.model,'alignment_projector')
    initial=tensor_digest(runtime.model.action_model)
    current=Windows('validation').get(0)['current']
    a=runtime.predict_action(current,7);b=runtime.predict_action(current,7)
    assert a.shape==(8,7) and np.array_equal(a,b) and np.isfinite(a).all()
    assert runtime.model.action_model.routing_trace==list(range(8))*4
    policy=Policy(runtime,'csa_attention');install()
    from isolated_render import test_ipc_equivalence
    ipc=test_ipc_equivalence(policy,out);policy.reset()
    assert policy.calls==0 and not runtime.reference_cache
    assert tensor_digest(runtime.model.action_model)==initial
    write(BASE/'deployment_verified.json',dict(status='completed',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],
        checkpoint_sha256=model['sha256'],contract=contract,physical_actions_exact_repeat=True,
        eight_readers_four_steps=True,IPC=ipc,counter_cache_RNG_reset=True,all_action_weights_unchanged=True,
        new_rollouts=0,new_training_updates=0))
    print('Strict CSA20k deployed native actor/IPC/reset; zero teacher and zero updates verified.',flush=True)


if __name__=='__main__':main()
