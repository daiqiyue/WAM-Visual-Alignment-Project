"""Freeze sample choice before measurements, and actually check shared capacity."""
import json, os
from pathlib import Path
from v33.common import ROOT,write,sha,digest,now
from v34 import safe_storage
from v6.data import Windows

BASE=Path(__file__).parent


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert json.loads((BASE/'CPU_completed.json').read_text())['status']=='completed_CPU_coordinate_and_loss_fixtures'
    samples={}
    for split in ['train','validation']:
        data=Windows(split);counts={t:0 for t in range(10)};specs=[]
        for i in range(5000):
            s=data.spec(i);ep=next(e for e in data.episodes if e['episode_index']==s['episode_index'])
            if counts[s['task_index']]>=2 or s['frame']+8>=ep['length']:continue
            specs.append(dict(index=i,spec=s,episode_length=ep['length']));counts[s['task_index']]+=1
            if all(n==2 for n in counts.values()):break
        assert len(specs)==20
        samples[split]=specs
    assert not {s['spec']['episode_index'] for s in samples['train']}&{s['spec']['episode_index'] for s in samples['validation']}
    sources=json.loads((ROOT/'alignment/v93_parallel_predictive_main/plan.json').read_text())['sources'].copy()
    for file in BASE.iterdir():
        if file.suffix in ['.py','.sbatch']:sources[str(file.relative_to(ROOT))]=sha(file)
    for f in ['alignment/v33/losses.py','alignment/v66_arps/sources/paper.html','alignment/v67_arps/teacher.py','alignment/v6/data.py','alignment/v7/runtime.py','alignment/v7/readout.py']:
        sources[f]=sha(ROOT/f)
    safe_storage.BASE=BASE;capacity=safe_storage.storage_check(300_000_000)
    p=dict(utc=now(),version='v97_native_H17_temporal_correspondence_feasibility',sources=sources,samples=samples,
        selection='First two near-valid deterministic Windows indices per task per split, independent of any model output/outcome. Validation can use same episode twice; count episodes explicitly.',
        actor='Original native784 warm C0, no32 replacement or extra branch; existing8zero-init multidepth bridges; frozen native base/QVLoRA + videoLoRA.',
        target='Frozen existing VJEPA2 train-standardized current and mean near[2,4,6,8] real4frame causal clip fields. Within-camera cross-time centered cosine matrix; bidirectional KL at temperature0.1.',
        layer=17,grid=[2,14,28],cameras=['external','wrist'],teacher_grid=[8,8],
        crop_mapping='Teacher resize292 then center crop256; nominal native grid samples u=(18+256*(i+.5)/8)/292; fixed separable bilinear matrix equivalent to align_cornersFalse, deterministic backward. Receptive fields are not claimed identical.',
        action_input='CurrentObservation and future noise only; groundtruth future exclusively objective/diagnostics. No action-attention bias/routing or innovation W.',
        compare=['nativecurrent_to_nativefuture','repeat_nativecurrent','teacher_repeat_current','spatially_shuffled_teacher_future'],
        gradient_train_indices=[samples['train'][0]['index'],samples['train'][1]['index']],
        store='Only small64x64relations, scalar gradients and fixedcontact RGB sheets. No full hidden-state cache, no newcheckpoint.',
        maximum_added_bytes=300000000,capacity=capacity,optimizer_updates=0,new_rollouts=0,
        method_scope='New feasibility after interface diagnosis. Differs from v33 Theia current-current relationMSE: existingVJEPA, current-futureKL on rawH17 actually read by actor, no independent projector. Not ARPS/DCWAM reproduction.',
        decision='No automatic main training. Require source/crop/time correctness, finite teacher targets and real native/video gradient evidence, inspect clean validation diagnostics before training design.',
        gain='unmeasured',GPU_policy='ece/coe-gpu/coe-ice, oneH100,45min; no GPU on login')
    p['identity_sha256']=digest(p)
    assert not (BASE/'plan.json').exists();write(BASE/'plan.json',p)
    write(BASE/'prepare_completed.json',dict(status='completed_sample_lock_and_capacity',CPU_job=os.environ.get('SLURM_JOB_ID'),plan_sha256=p['identity_sha256'],new_training_updates=0,new_rollouts=0))
    print('PLAN_LOCKED',p['identity_sha256'],flush=True)


if __name__=='__main__':main()
