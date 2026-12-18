"""New v18 final actor memories versus own clean and fixed C0; no policy rollout."""
import csv
import datetime
import gc
import json
import os
from pathlib import Path
import time
import traceback
import numpy as np
import torch
from torch.nn import functional as F
from v18.student import SemanticRuntime
from v18.driver import configure
from v16.data import Windows,augmented_cache
from v8.augmentation import augment_current
from v8.consistency import memory_consistency
from v6.checkpoint import load
from v6.readout import LAYERS
from .launch import HERE,ROOT,sha

def region(x,t,v):
    value=x.reshape(1,2,14,28,2048)
    if t is not None:value=value[:,t:t+1]
    if v is not None:value=value[:,:,:,14*v:14*(v+1)]
    return value.reshape(-1,2048).float()

@torch.no_grad()
def metrics(memory,clean,anchor,raw):
    def relative(a,b):return ((a-b).square().mean(-1)/b.square().mean(-1).clamp_min(1e-6)).mean()
    base=anchor.square().mean().sqrt();assert base>0
    return dict(own_clean_relative_MSE=float(relative(memory,clean)),C0_clean_relative_MSE=float(relative(memory,anchor)),
        C0_clean_token_cosine=float(F.cosine_similarity(memory,anchor,dim=-1).mean()),
        memory_RMS=float(memory.square().mean().sqrt()),C0_RMS=float(base),memory_to_C0_RMS_ratio=float(memory.square().mean().sqrt()/base),
        actual_residual_to_H17_RMS_ratio=float((memory-raw).square().mean().sqrt()/raw.square().mean().sqrt().clamp_min(1e-6)),
        actual_memory_elements_different_from_H17=float((memory!=raw).float().mean()))

@torch.no_grad()
def run(plan):
    assert torch.cuda.device_count()==1 and 'H100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    target=HERE/'summary.json';assert not target.exists()
    statuspath=HERE/'status.json';assert not statuspath.exists()
    status=dict(state='running',GPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],completed_states=[],new_training=0,new_rollouts=0)
    statuspath.write_text(json.dumps(status,indent=2)+'\n');started=time.monotonic()
    trainplan=json.loads((ROOT/'alignment/v18/training_plan.json').read_text());data=Windows('validation');anchors={};rows=[];checks=[]
    raw=Path(plan['measurements_path']);raw.parent.mkdir(parents=True,exist_ok=True);assert not raw.exists()
    alias=HERE/'measurements.csv';assert not alias.exists() and not alias.is_symlink();alias.symlink_to(raw)
    runtime=None
    try:
        for model in plan['models']:
            mode=model['mode'];out=HERE/'outputs'/mode
            torch.manual_seed(0);torch.cuda.manual_seed_all(0)
            runtime=configure(SemanticRuntime(out,mode,0,semantic_weight=trainplan['semantic_weight'],inference=True),trainplan,mode,'full')
            assert runtime.teacher is None and runtime.video_trainable
            (out/'initialization.json').write_text(json.dumps(runtime.initialization,indent=2)+'\n');runtime.model.eval()
            for state in model['states']:
                step=state['step']
                if step:
                    payload=load(state['checkpoint'],runtime);assert payload['step']==step;del payload
                original=json.loads(Path(state['validation']).read_text());references={r['sample']:r for r in original['samples']}
                for i in plan['validation_indices']:
                    item=data.get(i);key=item['key'];assert key==plan['validation_samples'][str(i)]
                    features,_=runtime.action_conditioning_pass(item['current'],900+i);memories=runtime.memories(features,item['current'])
                    assert not any(v.requires_grad for v in features.values())
                    clean=[v.detach() for v in memories]
                    if step==0:
                        if key not in anchors:anchors[key]=features[17].detach().cpu().clone()
                        else:assert torch.equal(anchors[key],features[17].detach().cpu())
                        assert all(torch.equal(m,features[17]) for m in memories)
                    anchor=anchors[key].cuda();del features,memories
                    official,_=augmented_cache().get(item,validation=True)
                    background,_=augment_current(item['background_current'],1900000+i)
                    branches=[('clean',item['current']),('official_optical',official),('background',background)]
                    for label,current in branches:
                        features,_=runtime.action_conditioning_pass(current,900+i);memories=runtime.memories(features,current)
                        if label!='clean':
                            observed=float(memory_consistency(memories,clean));expected=references[key][label+'_memory_error']
                            assert observed==expected,('Existing exact validation memory metric differs',mode,step,key,label,observed,expected)
                            checks.append(dict(model=mode,step=step,sample=key,branch=label,exact_original_memory_error=True,value=observed))
                        for depth,(m,c) in enumerate(zip(memories,clean)):
                            for name,t,v in [('all',None,None),('T0_external',0,0),('T0_wrist',0,1),('Tfuture_external',1,0),('Tfuture_wrist',1,1)]:
                                row=dict(model=mode,step=step,sample=key,task_index=item['task_index'],branch=label,reader=depth,video_layer=LAYERS[depth],region=name,
                                    **metrics(region(m,t,v),region(c,t,v),region(anchor,t,v),region(features[17],t,v)))
                                rows.append(row)
                        del features,memories
                    del clean,anchor
                status['completed_states'].append(dict(model=mode,step=step,windows=20));statuspath.write_text(json.dumps(status,indent=2)+'\n');print(json.dumps(status['completed_states'][-1]),flush=True)
            del runtime;runtime=None;gc.collect();torch.cuda.empty_cache()
        assert len(anchors)==20 and len(checks)==160 and len(rows)==9600
        with raw.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        groups={}
        numeric=[k for k in rows[0] if k not in ['model','step','sample','task_index','branch','reader','video_layer','region']]
        for row in rows:
            key=(row['model'],row['step'],row['branch'],row['region'])
            groups.setdefault(key,[]).append(row)
        aggregates=[]
        for key,part in groups.items():
            aggregates.append(dict(zip(['model','step','branch','region'],key),windows=len({r['sample'] for r in part}),readers=8,**{k:float(np.mean([r[k] for r in part])) for k in numeric}))
        result=dict(status='completed_fixed_existing_checkpoint_feature_drift',GPU_job=os.environ['SLURM_JOB_ID'],checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            plan_sha256=plan['identity_sha256'],elapsed_seconds=time.monotonic()-started,states=status['completed_states'],measurements_path=str(raw),measurements_sha256=sha(raw),
            matched_original_scalar_checks=len(checks),every_original_scalar_exact=True,rows=len(rows),summary=aggregates,
            new_training=0,new_rollouts=0,hidden_states_on_disk=0,C0_H17_RAM_reference_windows=20,human_reviews=0,
            interpretation='Existing seed0, fixed20 validation windows/10 episodes, repeated readers are not independent examples. Moving-clean target fit, fixed-C0 drift and residual size are diagnostics, not control benefit, collapse proof or a causal explanation of success/failure.')
        target.write_text(json.dumps(result,indent=2)+'\n');(HERE/'metric_reproduction.json').write_text(json.dumps(checks,indent=2)+'\n')
        status.update(state='completed',elapsed_seconds=result['elapsed_seconds'])
    except Exception:
        status.update(state='failed_diagnostic_not_model_result',error=traceback.format_exc());raise
    finally:
        statuspath.write_text(json.dumps(status,indent=2)+'\n');del runtime;gc.collect();torch.cuda.empty_cache()
