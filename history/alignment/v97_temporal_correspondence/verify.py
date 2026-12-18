"""Independently recompute every saved target KL and inspect the real gradient evidence."""
import json,os
from pathlib import Path
import numpy as np
import torch
from v33.common import ROOT,write,sha,now,digest
from .objective import bidirectional_KL

BASE=Path(__file__).parent


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES');torch.set_num_threads(4)
    p=json.loads((BASE/'plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    rec=json.loads((BASE/'GPU_completed.json').read_text());assert sha(rec['result'])==rec['sha256']
    r=json.loads(Path(rec['result']).read_text());assert r['optimizer_updates']==r['new_rollouts']==0
    assert r['trainable_parameters_unchanged'] and len(r['samples'])==40
    maxerr=0
    for row in r['samples']:
        assert sha(row['relation_file'])==row['relation_sha256']
        x=np.load(row['relation_file']);a={k:torch.from_numpy(x[k]) for k in x.files}
        assert all(v.shape==(1,2,64,64) and torch.isfinite(v).all() for v in a.values())
        val=float(bidirectional_KL(a['student'],a['teacher']));maxerr=max(maxerr,abs(val-row['KL']))
        assert abs(val-row['KL'])<5e-5
        for c,m in enumerate(row['cameras']):
            for field,left,right in [('native_KL','student','teacher'),('repeat_native_KL','repeat_student','teacher'),('repeat_teacher_KL','repeat_teacher','teacher')]:
                v=float(bidirectional_KL(a[left][:,c],a[right][:,c]));assert abs(v-m[field])<5e-5,(field,v,m[field])
        assert not row['mapping']['GT_future_in_condition'] and not row['teacher_metadata']['teacher_target_in_actor_input']
    assert len(r['gradient_measurements'])==20 and len(r['sampler_parity'])==2
    assert all(x['physical_action_exact'] for x in r['sampler_parity'])
    assert sum('auxiliary_gradient_video_LoRA' in x for x in r['gradient_measurements'])==2
    assert all(x['auxiliary_gradient_native_H17']>0 and x['current_gradient']>0 and x['future_gradient']>0 for x in r['gradient_measurements'])
    groups=[]
    for split in ['train','validation']:
        rows=[x for x in r['samples'] if x['split']==split]
        expected={x['index'] for x in p['samples'][split]};assert {x['index'] for x in rows}==expected
        for c,cam in enumerate(['external','wrist']):
            groups.append(dict(split=split,camera=cam,windows=len(rows),episodes=len({x['episode_index'] for x in rows}),
                **{key:float(np.mean([x['cameras'][c][key] for x in rows])) for key in ['native_KL','repeat_native_KL','repeat_teacher_KL','shuffled_teacher_KL','normalized_target_entropy','target_diagonal_mass','teacher_near_change_MSE']}))
    ratios=[.05*x['action_gradient_native_H17']/x['auxiliary_gradient_native_H17'] for x in r['gradient_measurements']]
    result=dict(status='completed_C0_temporal_correspondence_CPU_verified_no_training',utc=now(),CPU_job=os.environ.get('SLURM_JOB_ID'),
        GPU_job=r['GPU_job'],result=rec['result'],result_sha256=rec['sha256'],plan_sha256=p['identity_sha256'],
        maximum_CPU_GPU_KL_difference=maxerr,groups=groups,training_feature_gradient_weight_for_ratio5pct_median=float(np.median(ratios)),
        gradient_weight_scope='Diagnostic only:20clean train windows, H17 feature gradient, not chosen from OOD; no automatic weight or training admission.',
        trainable_parameters_unchanged=True,optimizer_updates=0,new_rollouts=0,training_admitted=False,figure=r['figure'])
    write(BASE/'completed.json',result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
