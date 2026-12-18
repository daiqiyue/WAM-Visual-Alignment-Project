"""Actual qualified checkpoint through the complete teacher-free deployment and IPC path."""
import json,os
import numpy as np
import torch
from v6.data import Windows
from v34.evaluate_repair import Policy,install
from .common import BASE,ROOT,plan,sources,allocation,now,write
from .inference import restore

def main():
    allocation();torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    identity=plan();sources(identity)
    proof=json.loads((BASE/'future_qualification_verified.json').read_text());assert proof['status']=='completed'
    out=BASE/'deployment_probe16';assert not out.exists();out.mkdir()
    runtime,contract=restore(out,'future',proof['checkpoint'],16)
    assert runtime.teacher is None and not hasattr(runtime.model,'state_heads')
    current=Windows('train').get(0)['current']
    a=runtime.predict_action(current,7);b=runtime.predict_action(current,7)
    assert np.array_equal(a,b) and a.shape==(8,7)
    policy=Policy(runtime,'future');install()
    from isolated_render import test_ipc_equivalence
    result=test_ipc_equivalence(policy,out)
    policy.reset();assert policy.calls==0 and len(runtime.reference_cache)==0
    write(BASE/'deployment_verified.json',dict(status='completed',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],
        checkpoint_sha256=proof['checkpoint_sha256'],checkpoint_step=16,contract=contract,
        direct_physical_action_exact_repeat=True,IPC=result,counter_and_cache_reset=True,
        online_teacher=False,source='fixed cleantrain currentobservation, no evaluation imagery',new_rollouts=0,new_policy_updates=0))
    print('Strict fullC0 checkpoint restore, teacher-free native physical actions and PolicyIPC passed',flush=True)
if __name__=='__main__':main()
