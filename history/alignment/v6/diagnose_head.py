"""Frozen-checkpoint action diagnostics; no training or simulator rollouts."""
import gc
import json
import os
import traceback
import numpy as np
import torch
from .runtime import BASE, Runtime, write
from .checkpoint import load
from .data import Windows
from v3.runtime import V3Runtime

@torch.no_grad()
def main():
    out=BASE/'outputs/head_diagnostic_attempt0'
    assert not (out/'status.json').exists(), 'Refuse overwrite'
    out.mkdir(parents=True,exist_ok=True)
    status=dict(status='running',job_id=os.environ['SLURM_JOB_ID'],rows=0)
    write(out/'status.json',status)
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    protocol=json.loads((BASE/'outputs/full_data500_attempt0/multilayer_baseline/seed0/protocol.json').read_text())
    specs=protocol['validation_specs'];assert len(specs)==20
    models=[('C0',None),('scratch500',BASE/'outputs/full_data500_attempt0/multilayer_baseline/seed0/step_00500_control_locked.pt'),
            ('scratch5000',BASE/'outputs/adequacy5000_attempt0/multilayer_baseline/seed0/step_05000_locked.pt')]
    write(out/'protocol.json',dict(models=[dict(name=n,checkpoint=None if p is None else str(p)) for n,p in models],
          validation_specs=specs,conditions=['native4','native16','zero_memory4'],
          video_seed_rule='900+position',action_seed_rule='901+position',
          labels_only_for_metrics=True,zero_memory_is_out_of_distribution=True,
          no_training=True,no_closedloop_success_claim=True))
    try:
        for name,checkpoint in models:
            if checkpoint is None:
                runtime=V3Runtime(out/name,mode='frozen_video_baseline',action_update='lora',seed=0)
            else:
                runtime=Runtime(out/name,'multilayer_baseline',seed=0,inference=True)
                state=load(checkpoint,runtime);del state
            runtime.model.eval().requires_grad_(False)
            data=Windows('validation');head=runtime.model.action_model
            native=head if checkpoint is None else head.native
            assert native.num_inference_timesteps==4
            for position,spec in enumerate(specs):
                item=data.at(spec);current=item['current']
                features,_=runtime.action_conditioning_pass(current,900+position)
                memory=features[17] if checkpoint is None else runtime.memories(features,current)
                del features
                state=torch.from_numpy(item['state'])[None].cuda().to(native.dtype)
                target=item['actions'][:,:7];mask=item['action_mask'][:,:7]
                outputs={}
                for condition,steps in [('native4',4),('native16',16),('zero_memory4',4)]:
                    selected=memory
                    if condition=='zero_memory4':
                        selected=torch.zeros_like(memory) if checkpoint is None else [torch.zeros_like(m) for m in memory]
                    native.num_inference_timesteps=steps
                    torch.manual_seed(901+position);torch.cuda.manual_seed_all(901+position)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        pred=head.predict_action(selected,state)[0,:,:7].float().cpu().numpy()
                    native.num_inference_timesteps=4
                    assert pred.shape==(8,7) and np.isfinite(pred).all()
                    outputs[condition]=pred
                    clipped=np.clip(pred,-1,1)
                    row=dict(model=name,condition=condition,sample=item['key'],task=spec['task_index'],
                             motion_MSE=float((((clipped[:,:6]-target[:,:6])**2)*mask[:,:6]).sum()/mask[:,:6].sum()),
                             gripper_accuracy=float((((clipped[:,6]>=.5)==(target[:,6]>=.5))*mask[:,6]).sum()/mask[:,6].sum()),
                             clipping_fraction=float(((np.abs(pred)>1)*mask).sum()/mask.sum()),
                             predicted_motion_RMS=float(np.sqrt(np.mean(clipped[:,:6]**2))),
                             native_action_dtype=str(native.dtype),
                             delta_from_native4_RMS=float(np.sqrt(np.mean((pred-outputs['native4'])**2))))
                    with (out/'metrics.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
                    status['rows']+=1
                del memory,selected,state
                write(out/'status.json',status)
            del head,native,runtime,data;gc.collect();torch.cuda.empty_cache()
        assert status['rows']==180
        status['status']='completed'
    except Exception:
        status.update(status='failed',error=traceback.format_exc());raise
    finally:write(out/'status.json',status)

if __name__=='__main__':main()
