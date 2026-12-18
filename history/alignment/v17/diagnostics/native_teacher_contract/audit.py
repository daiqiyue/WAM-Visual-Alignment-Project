"""Actual CPU native-data/old-teacher interface test; never loads a visual encoder."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import traceback
import numpy as np
import torch
from v16.data import Windows
from v6.teachers import PatchTeacher,arrange_patches
from .native_rgb import loss_only_teacher_rgb,native_target_cache_key
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    plan=json.loads((HERE/'plan.json').read_text());target=HERE/'summary.json';assert not target.exists()
    for name,value in plan['sources'].items():assert sha(ROOT/name)==value,name
    data={s:Windows(s) for s in ['train','validation']};records=[]
    for spec in plan['fixed_samples']:
        item=data[spec['split']].get(spec['index']);assert item['key']==spec['sample']
        rgb,meta=loss_only_teacher_rgb(item,data[spec['split']])
        altered=dict(item,actions=None,state=None,background_current=None)
        other,_=loss_only_teacher_rgb(altered,data[spec['split']]);assert np.array_equal(rgb,other)
        records.append(dict(sample=item['key'],split=spec['split'],source_shapes=list(rgb.shape),metadata=meta))
    # Constructor bypass is intentional: this checks the actual loader API, not teacher quality.
    stub=object.__new__(PatchTeacher);called=[]
    def forbidden_encoder(*args,**kwargs):called.append(True);raise AssertionError('No visual encoder is allowed in this CPU API audit')
    stub.encode=forbidden_encoder
    sample=data['train'].get(plan['fixed_samples'][0]['index'])
    try:stub.targets(sample,data['train'])
    except ValueError as error:
        old_error=dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc())
        assert 'too many values to unpack' in str(error)
    else:raise AssertionError('Expected old tuple-style episode API to reject native dictionary loader')
    assert not called and not torch.cuda.is_initialized()
    # Explicit CPU coordinate payload checks exact t,row,external/wrist-column flattening.
    encoded=torch.empty((2,2,14,14,4))
    for t in [0,1]:
        for v in [0,1]:
            for y in range(14):
                for x in range(14):encoded[t,v,y,x]=torch.tensor([t,v,y,x])
    arranged=arrange_patches(encoded)
    assert arranged.shape==(1,784,4)
    for t in [0,1]:
        for v in [0,1]:
            for y in range(14):
                for x in range(14):assert torch.equal(arranged[0,t*392+y*28+v*14+x],encoded[t,v,y,x])
    h=records[0]['metadata']['RGB_sha256'][0][0]
    keys={native_target_cache_key('same_teacher','native_render',h,t,v) for t in [0,1] for v in [0,1]}
    assert len(keys)==4 and native_target_cache_key('same_teacher','old_render',h,0,0) not in keys
    assert native_target_cache_key('same_teacher','native_render','f'*64,0,0) not in keys
    result=dict(status='completed_CPU_native_teacher_interface_contract',passed=True,CPU_job=os.environ['SLURM_JOB_ID'],checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_plan_sha256=sha(HERE/'plan.json'),records=records,old_interface_error=old_error,old_episode_API='tuple(episode,frames)',native_episode_API='dict of clean_RGB/background_RGB/frames/proprio',
        proposed_native_RGB_adapter_passed=True,spatial_camera_time_layout_exact=True,cache_key_domain_RGB_time_view_separation=True,
        teacher_encoder_runs=0,CUDA_initialized=False,new_GPU_jobs=0,new_training=0,new_rollouts=0,
        impact='Prospective reuse guard only. v16/v17 have no external teacher and do not call this old API; historical v11 used the old tuple loader. No historical model or result is invalidated.',
        temporal_limit='Adapter intentionally preserves current/first-future semantics. Future latent aggregates RGB2/4/6/8; this test is not full future supervision or a trained representation-quality test.')
    target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['records','old_interface_error']},indent=2))
if __name__=='__main__':main()
