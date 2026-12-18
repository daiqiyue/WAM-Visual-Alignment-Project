"""Check action sensitivity to the current-token mean and the remaining spatial difference."""
from collections import defaultdict
from contextlib import contextmanager
import hashlib
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import json

import numpy as np
import torch
from research_week_20261204.endpoint_visual_drift.measure import capture_start
from research_week_20261204.first_action_sensitivity.analyze import (
    ALIGN, STUDY, STATE_FIELDS, csv_out, load, sha, trial,
)
from research_week_20261204.verified_development import verified
from teacher_mean_alignment.train import checked as training_plan
from v3.evaluate import Policy
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load as load_checkpoint
from v97_temporal_correspondence.objective import native_fields
from v103_action_key_relation.capture import projections
from v124_future_noise_medoid.screen import checked as base_plan, restore
from v499_authorized_ice_evaluation.dispatch import live_allocation
from wrappers.models import CurrentObservation

HERE = Path(__file__).resolve().parent
MODES = ('sham','mean','spatial_remainder','full_current')


def current(x):
    assert x.shape[0:2] == (1,784)
    return x.view(1,2,14,2,14,-1)[:,0]


def make_variants(source, reference):
    # The identical linear crop and pooling operator used by the mean-alignment loss.
    delta = reference.float() - source.float()
    mean_delta = native_fields(delta)[:,0].mean(-2)
    constant = mean_delta[:,None,:,None,:]
    src,ref = current(source),current(reference)
    changes = {'mean':src.float()+constant,'spatial_remainder':ref.float()-constant,'full_current':ref}
    values = {'sham':source}
    for key,value in changes.items():
        v=source.clone()
        current(v).copy_(value)
        assert torch.equal(v[:,392:],source[:,392:])
        values[key]=v
    assert torch.equal(current(values['full_current']),ref)
    # Quantification after casting to the actual inference dtype.
    measured_mean = native_fields(values['mean'].float()-source.float())[:,0].mean(-2)
    measured_remainder = native_fields(values['spatial_remainder'].float()-source.float())[:,0].mean(-2)
    stats = torch.stack([mean_delta.square().mean(), (measured_mean-mean_delta).square().mean(),
                         measured_remainder.square().mean()])
    return values,stats


@contextmanager
def replace_maps(head, originals, replacements):
    counts=defaultdict(int)
    handles=[]
    def hook(k,y):
        assert torch.equal(y,originals[k]), k
        counts[k]+=1
        return replacements[k]
    try:
        for k,layer in projections(head).items():
            if k in replacements:
                handles.append(layer.register_forward_hook(lambda m,a,y,k=k:hook(k,y)))
        yield
    finally:
        for h in handles:
            h.remove()
    assert set(counts)==set(originals) and set(counts.values())=={4}


def current_obs(row, start):
    path=Path(row['metadata']).with_name('first_current_before_guard.npz')
    with np.load(path,allow_pickle=False) as data:
        obs=CurrentObservation(data['image'],data['wrist_image'],data['proprio'],str(data['instruction'].item()))
    for k,x in [('external',obs.image),('wrist',obs.wrist_image),('proprio',obs.proprio)]:
        assert hashlib.sha256(x.tobytes()).hexdigest()==start[k]
    assert obs.instruction==start['instruction']
    return obs


@torch.no_grad()
def run():
    job=live_allocation()['JobId']
    assert 'H100' in torch.cuda.get_device_name()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    protocol=load(HERE/'protocol.json')
    assert all(sha(p)==h for p,h in protocol['sources'].items())
    manifest=load(HERE.parent/'research_manifest.json')['existing_fixed_experiment']
    ev=load(ALIGN/'v110_key_selected_evaluation/evaluation_protocol.json')
    specs={c['case_id']:dict(c,protocol=ev['identity_sha256']) for c in ev['cases']}
    refs={}
    arm='mean_none'
    records=verified(arm,manifest,list(specs),refs)
    previous=load(HERE.parent/'endpoint_visual_drift/mean_none_GPU_7546507/completed.json')
    assert len(records)==previous['exact_first_action_hashes']==140
    audit=previous['training_audit']
    assert sha(audit['path'])==audit['sha256']
    trained=load(audit['path'])['result']
    out=HERE/('GPU_'+job)
    out.mkdir()
    clean={}
    metrics=[]
    quantization=[]
    with TemporaryDirectory() as tmp:
        rt=restore(Path(tmp)/'runtime',base_plan())
        state=load_checkpoint(trained['checkpoint'],rt,training_plan(arm))
        assert state['step']==30000
        del state
        rt.model.eval()
        assert fingerprint(rt.model)==trained['fingerprint'] and rt.teacher is None and rt.video_offset==0
        policy=Policy(rt)
        def act(obs):
            reset=policy.reset()
            assert reset['RNG_seed']==7 and policy.calls==0
            return policy.action(obs,7)
        for cid,row in records.items():
            start=trial(row,specs[cid])
            obs=current_obs(row,start)
            with capture_start(rt.model.action_model) as (raw,counters):
                native=act(obs)
            assert set(counters.values())=={4} and len(raw)==8
            with Path(row['metadata']).with_name('action_trace.jsonl').open() as f:
                archived=json.loads(f.readline())
            assert hashlib.sha256(native.tobytes()).hexdigest()==archived['action_sha256']
            if row['suite']=='clean':
                clean[cid]=(start,native,raw)
                continue
            clean_id=f"clean_t{row['task_index']:02}_i{row['init_state_id']:02}"
            c,clean_action,clean_raw=clean[clean_id]
            assert all(start[k]==c[k] for k in STATE_FIELDS)
            values={k:{} for k in MODES}
            stats=[]
            for k,x in raw.items():
                examples,q=make_variants(x,clean_raw[k])
                stats.append(q)
                for mode,y in examples.items():
                    values[mode][k]=y
            q=torch.stack(stats).mean(0).sqrt().tolist()
            quantization.append(dict(case=cid,target_mean_RMS=q[0],mean_mode_rounding_RMS=q[1],remainder_mean_leak_RMS=q[2]))
            def distances(action):
                difference=np.abs(action.astype(np.float64)-clean_action)
                return (float(difference[:,:3].mean()),float(difference[:,3:6].mean()),int(np.count_nonzero(difference[:,6])))
            native_t,native_r,native_g=distances(native)
            for mode in MODES:
                with replace_maps(rt.model.action_model,raw,values[mode]):
                    a=act(obs)
                if mode=='sham':
                    assert np.array_equal(a,native)
                dt,dr,dg=distances(a)
                metrics.append(dict(case=cid,clean=clean_id,category=row['category'],task=row['task_index'],mode=mode,
                                    native_translation=native_t,translation=dt,translation_reduction=native_t-dt,
                                    native_rotation=native_r,rotation=dr,rotation_reduction=native_r-dr,
                                    native_grip_disagreements=native_g,grip_disagreements=dg))
            if len(quantization)%20==0:
                print('Verified paired starts',len(quantization),flush=True)
        assert fingerprint(rt.model)==trained['fingerprint']
    assert len(metrics)==480 and len(clean)==20 and len(quantization)==120
    categories=('Light Conditions','Background Textures','Sensor Noise')
    summary=[]
    for cat in categories:
        for mode in MODES:
            rows=[r for r in metrics if r['category']==cat and r['mode']==mode]
            assert len(rows)==40
            summary.append(dict(category=cat,mode=mode,n=40,median_translation=median(r['translation'] for r in rows),
                                median_paired_reduction=median(r['translation_reduction'] for r in rows),
                                closer=sum(r['translation_reduction']>0 for r in rows),
                                farther=sum(r['translation_reduction']<0 for r in rows),
                                median_rotation=median(r['rotation'] for r in rows)))
    for name,rows in [('summary',summary),('cases',metrics),('precision',quantization)]:
        csv_out(out/f'{name}.csv',rows)
    result=dict(job=job,protocol_sha256=sha(HERE/'protocol.json'),checkpoint=trained['checkpoint'],source_proofs=refs,
                archived_exact=140,sham_exact=120,starts=120,action_chunks=620,new_rollouts=0,policy_updates=0,
                output_sha256={p.name:sha(p) for p in out.glob('*.csv')})
    (out/'completed.json').write_text(json.dumps(result,indent=2))
    print(summary,flush=True)


if __name__=='__main__':
    run()
