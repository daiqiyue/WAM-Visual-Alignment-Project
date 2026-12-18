"""Independent CPU inspection of both actual qualification checkpoints."""
import copy
import gzip
import os
from pathlib import Path
import torch
from .common import BASE, ROOT, ARMS, checked, read, write, sha, digest, done


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert not (BASE/'qualification_verified.json').exists()
    pointer=read(BASE/'qualification_gpu_completed.json');done(pointer['job'])
    assert sha(pointer['path'])==pointer['sha256'];proof=read(pointer['path'])
    regression=read(proof['zero_regression']);gradient=read(proof['gradient_proof'])
    assert regression['updates']==17 and regression['all_exact'] and len(regression['rows'])==17
    assert len(gradient['rows'])==10
    assert all(r['video_gradient']>0 and r['bridge_gradient']>0 and r['same_native_action_and_time_inputs']
               and r['velocity_shape']==[4,8,8] for r in gradient['rows'])
    results={};execution={}
    for arm in ARMS:
        p=checked(arm);r=proof['results'][arm]
        assert r['plan']==p['identity_sha256'] and r['arm']==arm and r['retained_new_updates']==16
        assert r['initial_fingerprint']==r['fixed_reference_fingerprint']==p['initialization']['fingerprint']
        for key in ('optimizer_rng_parameters_next_update_exact','cold_restore_and_next_update_exact',
                    'physical_action_cold_restore_exact','reference_removed_inference_exact',
                    'reference_not_registered_in_model','teacher_not_in_policy'):
            assert r[key],key
        receipt=r['checkpoint'];path=Path(receipt['path'])
        assert path.stat().st_size==receipt['bytes']<=100_000_000 and sha(path)==receipt['sha256']
        with gzip.open(path,'rb') as stream:x=torch.load(stream,map_location='cpu',weights_only=False)
        assert x['plan_sha256']==p['identity_sha256'] and x['sources']==p['sources']
        assert x['step']==10016 and x['exact_training_resume_available']
        assert len(x['parameters'])==336 and sum(v.numel() for v in x['parameters'].values())==8160256
        assert all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in x['parameters'].values())
        assert len(x['optimizer']['state'])==336
        for v in x['optimizer']['state'].values():
            assert all(v[k].dtype==torch.float32 and torch.isfinite(v[k]).all() for k in ('exp_avg','exp_avg_sq'))
        assert sha(r['updates_path'])==r['updates_sha256']
        results[arm]=r;del x
        train=copy.deepcopy(p);train.pop('identity_sha256')
        train['qualification_plan']=p['identity_sha256']
        train['segmentation']=dict(boundary_offset=2500,total_new_updates=5000,qualification_prefix_updates=16,
                                   cross_allocation_next_update_exact_required=True)
        files=[BASE/'segments.py',BASE/'TRAIN_GPU.sbatch',BASE/'audit.py',BASE/'AUDIT_CPU.sbatch',BASE/'plans'/f'{arm}.json']
        train['sources'].update({str(f.relative_to(ROOT)):sha(f) for f in files})
        train['identity_sha256']=digest(train);write(BASE/'training_plans'/f'{arm}.json',train)
        execution[arm]=train['identity_sha256']
    assert results[ARMS[0]]['checkpoint']['sha256']!=results[ARMS[1]]['checkpoint']['sha256']
    write(BASE/'qualification_verified.json',dict(audit_job=os.environ['SLURM_JOB_ID'],GPU_job=pointer['job'],
        status='completed',both_arms_passed=True,results=results,training_plans=execution,
        zero_regression_sha256=sha(proof['zero_regression']),gradient_proof_sha256=sha(proof['gradient_proof']),
        newly_retained_updates_per_arm=16,new_rollouts=0))
    print('REAL_PAIRED16_COLD_RESTORE_AND_NATIVE_REGRESSION_VERIFIED',flush=True)


if __name__=='__main__':main()
