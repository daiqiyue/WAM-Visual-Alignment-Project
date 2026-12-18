"""Admission to sixteen-update qualification only, never main training."""
import json,os
from pathlib import Path
from v33.common import ROOT,write,sha,digest,now
from v34 import safe_storage

BASE=Path(__file__).parent


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    p0=ROOT/'alignment/v97_temporal_correspondence/plan.json';p=json.loads(p0.read_text())
    proof=ROOT/'alignment/v97_temporal_correspondence/completed.json';r=json.loads(proof.read_text())
    assert r['status']=='completed_C0_temporal_correspondence_CPU_verified_no_training'
    assert sha(r['result'])==r['result_sha256']
    sources=p['sources'].copy()
    for f in [p0,proof]:sources[str(f.relative_to(ROOT))]=sha(f)
    for f in BASE.iterdir():
        if f.suffix in ['.py','.sbatch']:sources[str(f.relative_to(ROOT))]=sha(f)
    for f,h in sources.items():assert sha(ROOT/f)==h,f
    safe_storage.BASE=BASE;capacity=safe_storage.storage_check(900000000)
    plan=dict(utc=now(),sources=sources,arms=['none','current','future'],seed=0,
        updates=16,next_update_restore_probes=2,alignment_weight=r['training_feature_gradient_weight_for_ratio5pct_median'],
        weight_selection='Median lambda for5% H17 aux/action gradient ratio on20prelockedcleantrainwindows; same lambda used current/future. Not a promise of5% parameter gradients/full training.',
        optimizer='All existing trainables LR1e-5; AdamW beta(.9,.95),wd1e-8,clip1; native4 noise repeats,batch1.',
        input='Original784nativeH17 + existing8multidepthresiduals; frozen originalactionbase,QVLoRA/videoLoRA/bridge trainable. No new head/state/predictor parameters.',
        common_initialization='Independent freshC0, originalWarmRuntime seed0/bridge7000; qualification endpoints not main initialization.',
        data='OnlycleanLIBERO10,original308train/71validationepisode split. NoPlus inputs/augmentation/W.',
        control='All3same architecture. current aligns studentcurrent_to_studentfuture against teachercurrent_to_teachercurrent; future against teachercurrent_to_teachernear. none noaux. Thus temporal target is isolated.',
        qualification='16realupdates fromC0; savefullFP32AdamW/RNG; real load then17th update twice exact; rollback16; deployed teacher removal actions exact; independentCPU commoninit/coverage/source/checkpoint proof.',
        reserved_new_bytes=900000000,maximum_one_checkpoint_bytes=250000000,capacity=capacity,main_training_admitted=False,new_rollouts=0,
        limits='Qualification only, not convergence or control. No automatic5000/longtraining or eval submission.')
    plan['identity_sha256']=digest(plan)
    assert not (BASE/'plan.json').exists();write(BASE/'plan.json',plan)
    write(BASE/'prepare_completed.json',dict(status='admitted_three16update_qualifications_only',CPU_job=os.environ.get('SLURM_JOB_ID'),plan_sha256=plan['identity_sha256'],capacity=capacity))
    print('ADMITTED_16_ONLY',plan['identity_sha256'],flush=True)


if __name__=='__main__':main()
