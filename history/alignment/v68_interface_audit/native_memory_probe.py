"""One native head, three memory routes, zero optimizer updates and rollouts."""
import gc
import json
import os
import traceback
import numpy as np
import torch
from torch.nn import functional as F
from .prepare import ROOT,BASE,sha,write
from .probe import memory_metrics,seeded_native,state_input,physical
from v6.data import Windows
from v6.checkpoint import load
from v6.readout import tensor_digest
from v67_arps.runtime import Runtime
from v67_arps.common import allocation,sources,plan as training_plan


def pooled_native32(value):
    b,n,d=value.shape;assert n==784
    # T,row,camera,column -> T,camera,channels,row,column. Preserve both
    # current/future latent slots and both camera groups, pool each14x14 to2x4.
    x=value.reshape(b,2,14,2,14,d).permute(0,1,3,5,2,4)
    x=F.adaptive_avg_pool2d(x.reshape(b*4,d,14,14).float(),(2,4))
    return x.reshape(b,2,2,d,2,4).permute(0,1,2,4,5,3).reshape(b,32,d).to(value.dtype)


def metrics(runtime,context,item,index):
    native=runtime.model.action_model.native;state=state_input(runtime,item)
    actions=torch.from_numpy(item['actions'])[None].cuda().to(native.dtype)
    mask=torch.from_numpy(item['action_mask'])[None].cuda().float();repeat=4
    seed=900+index;torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        loss=native(context.repeat(repeat,1,1),actions.repeat(repeat,1,1),mask.repeat(repeat,1,1),state.repeat(repeat,1,1))
    sample=seeded_native(runtime,context,state,seed)
    mse=((sample.float()-actions.float()).square()*mask).sum()/mask.sum()
    return dict(FM_loss=float(loss),sampled_normalized_MSE=float(mse),memory=memory_metrics(context))


def main():
    allocation();torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=json.loads((BASE/'memory_probe_plan.json').read_text())
    for path,expected in p['sources'].items():assert sha(ROOT/path)==expected,path
    sources(training_plan());data=Windows('validation')
    runtime=Runtime(BASE/'native_memory_GPU','none',inference=True);runtime.model.eval()
    for handle in runtime._observers:handle.remove()
    runtime._observers=[];rows=[]
    for stage in ['C0','none20000']:
        if stage=='none20000':
            info=p['model'];assert sha(info['checkpoint'])==info['sha256']
            payload=load(info['checkpoint'],runtime);assert payload['step']==20000;del payload
        before=tensor_digest(runtime.model.action_model)
        for index in p['validation_indices']:
            item=data.get(index);features,_=runtime.action_conditioning_pass(item['current'],900+index)
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):_,learned=runtime.model.action_model.memory(features)
            memories={'native_dense784':features[17],'native_pooled32':pooled_native32(features[17]),'learned32':learned}
            for route,context in memories.items():
                r=dict(stage=stage,route=route,index=index,sample=item['key'],**metrics(runtime,context,item,index))
                rows.append(r);print(stage,route,index,r['FM_loss'],r['sampled_normalized_MSE'],flush=True)
        assert tensor_digest(runtime.model.action_model)==before
        write(BASE/'native_memory_progress.json',dict(status='running',completed_stage=stage,rows=rows,new_updates=0,new_rollouts=0))
    write(BASE/'native_memory_completed.json',dict(status='completed',job_id=os.environ['SLURM_JOB_ID'],plan_sha256=p['identity_sha256'],rows=rows,
        all_action_weights_unchanged=True,new_updates=0,new_rollouts=0,
        scope='offline diagnostic memory substitution, not a trained deployable variant or control success rate'))


if __name__=='__main__':
    try:main()
    except Exception:
        write(BASE/'native_memory_failed.json',dict(status='failed',traceback=traceback.format_exc(),new_updates=0,new_rollouts=0))
        raise
