"""Independently inspect the actual 12,500 boundary on an allocated CPU node."""

from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path

import torch

from .audit import checkpoint
from .common import BASE,ROOT,digest,read,sha,write
from .state_digest import digest_state


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(4)
    p=read(BASE/'segmented_plan.json')
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for name,value in p['sources'].items():
        assert sha(ROOT/name)==value,name
    path=BASE/'segmentation/boundary_7262336.json'
    b=read(path)
    assert b['job']=='7262336' and b['step']==12500 and b['plan']==p['identity_sha256']
    assert sha(b['segment_receipt'])==b['segment_receipt_sha256']
    r=read(b['segment_receipt'])
    assert r['retained_main_updates']==2484 and r['discarded_probe_calls']==1
    assert sha(r['updates_path'])==r['updates_sha256']
    rows=[json.loads(line) for line in Path(r['updates_path']).read_text().splitlines()]
    assert len(rows)==2484
    for actual,expected in zip(rows,p['schedule'][16:2500]):
        assert actual['step']==expected['index']+1 and actual['key']==expected['reference']['key']
    x=checkpoint(b['checkpoint'],p,12500)
    assert x['coverage']==b['coverage']==r['coverage']
    expected=p['schedule'][:2500]
    assert x['coverage']['split']=='train'
    assert x['coverage']['windows']==sorted({v['reference']['key'] for v in expected})
    assert x['coverage']['episodes']==sorted({v['window']['episode_index'] for v in expected})
    actual=digest_state(dict(parameters=x['parameters'],optimizer=x['optimizer'],rng=x['rng']))
    assert actual==b['full_training_state_sha256']==r['full_training_state_sha256']
    h=hashlib.sha256()
    for name,value in x['parameters'].items():
        h.update(name.encode())
        h.update(value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    assert h.hexdigest()==b['fingerprint']==r['fingerprint']
    names=[name for group in x['optimizer_parameter_names'] for name in group]
    assert len(names)==len(set(names))==len(x['parameters'])
    assert set(names)==set(x['parameters'])
    ids=[value for group in x['optimizer']['param_groups'] for value in group['params']]
    assert len(ids)==len(set(ids))==len(names)
    assert set(x['optimizer']['state']).issubset(ids)
    steps=[]
    for state in x['optimizer']['state'].values():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):
                assert torch.isfinite(value).all(),key
                if key in ('exp_avg','exp_avg_sq'):
                    assert value.dtype==torch.float32
        steps.append(int(state['step']))
    assert b['next_update_probe']['discarded'] and b['next_update_probe']['record']['step']==12501
    proof=dict(cpu_job=os.environ['SLURM_JOB_ID'],utc=datetime.now(timezone.utc).isoformat(),
               root_gpu_job=b['job'],plan=p['identity_sha256'],checkpoint=b['checkpoint'],step=12500,
               full_parameters_optimizer_rng_sha256_exact=True,fingerprint_exact=True,
               optimizer_moments_finite_fp32=True,optimizer_state_entries=len(steps),
               optimizer_step_min=min(steps),optimizer_step_max=max(steps),
               trainable_tensors=len(x['parameters']),trainable_parameters=sum(v.numel() for v in x['parameters'].values()),
               actual_new_updates_including_qualification=2500,
               train_episodes=x['coverage']['unique_episodes'],unique_windows=x['coverage']['unique_windows'],
               main_rows_2484_exact_global_schedule=True,extra12501_probe_discarded=True,
               gpu_cold_next_update_scope='Must separately inspect actual second-allocation GPU receipt; CPU audit does not prove it.',
               new_training_updates=0,new_rollouts=0,source_sha256=sha(Path(__file__)))
    write(BASE/'segmentation/boundary_cpu_verified.json',proof)
    print('ACTUAL12500_CHECKPOINT_FULL_STATE_VERIFIED',json.dumps(proof),flush=True)


if __name__=='__main__':
    main()
