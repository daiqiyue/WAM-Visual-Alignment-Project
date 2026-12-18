"""Independent CPU audit of real GPU qualification or the final checkpoint."""

from argparse import ArgumentParser
import gzip
import hashlib
import io
import os

import torch

from .common import BASE, ARMS, START, QUALIFY, checked, done, read, sha, write


def checkpoint(receipt,p,step):
    assert sha(receipt['path'])==receipt['sha256']
    with gzip.open(receipt['path'],'rb') as f:
        raw=f.read()
    assert len(raw)==receipt['uncompressed_bytes']
    assert hashlib.sha256(raw).hexdigest()==receipt['uncompressed_sha256']
    x=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False)
    assert x['step']==step and x['plan_sha256']==p['identity_sha256']
    assert x['sources']==p['sources'] and x['exact_training_resume_available']
    assert x['optimizer']['state']
    assert all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in x['parameters'].values())
    return x


def main():
    cli=ArgumentParser()
    cli.add_argument('stage',choices=('qualification','final'))
    options=cli.parse_args()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(4)
    p=checked()
    if options.stage=='qualification':
        pointer=read(BASE/'qualification_gpu_completed.json')
        done(pointer['job'])
        assert sha(pointer['path'])==pointer['sha256']
        r=read(pointer['path'])
        assert r['plan']==p['identity_sha256'] and r['same_common_initialization']
        assert len({v['initial_fingerprint'] for v in r['results'].values()})==1
        assert set(r['results'])==set(ARMS)
        for arm,result in r['results'].items():
            assert result['retained_new_updates']==16 and result['actual_update_calls']==19
            assert result['optimizer_rng_parameters_next_update_exact'] and result['cold_restore_and_next_update_exact']
            assert result['physical_action_cold_restore_exact'] and result['teacher_not_in_policy']
            assert result['original_8_readers_4_sampling_steps']
            assert sha(result['updates_path'])==result['updates_sha256']
            x=checkpoint(result['checkpoint'],p,START+QUALIFY)
            assert x['coverage']==result['coverage']
            assert result['coverage']['unique_windows']==16
            if arm==ARMS[0]:
                assert result['old_native_prefix_exact']
            else:
                assert result['first_update']['gradient']['video_lora_gradient']>0
                assert result['first_update']['gradient']['bridge_gradient']>0
            del x
        write(BASE/'qualification_verified.json',dict(audit_job=os.environ['SLURM_JOB_ID'],plan=p['identity_sha256'],
              both_arms_passed=True,results=r['results'],gpu_receipt_sha256=pointer['sha256'],
              matched_baseline_reuse='Same zero-aux update code and exact17-update prefix; original completed5k endpoint retained. Not a newly trained independent seed.',
              retained_new_updates=32,actual_update_calls=38,new_rollouts=0))
        print('BOTH_NATIVE_KV_QUALIFICATIONS_VERIFIED',flush=True)
    else:
        pointer=read(BASE/'training_gpu_completed.json')
        done(pointer['job'])
        assert sha(pointer['path'])==pointer['sha256']
        r=read(pointer['path'])
        assert r['plan']==p['identity_sha256'] and r['newly_retained_updates_including_qualification']==5000
        assert r['main_actual_update_calls']==4984
        assert r['full_optimizer_rng_parameter_restore'] and r['physical_action_restore_exact']
        x=checkpoint(r['checkpoint'],p,15000)
        assert x['coverage']==r['coverage'] and r['coverage']['unique_episodes']==308
        assert r['matched_native_reference']==p['matched_native_endpoint']
        write(BASE/'training_verified.json',dict(audit_job=os.environ['SLURM_JOB_ID'],plan=p['identity_sha256'],
              completed=True,result=r,checkpoint_fp32_optimizer_rng_sources_verified=True,new_rollouts=0))
        print('NATIVE_KV_MAIN5000_VERIFIED',flush=True)


if __name__=='__main__':
    main()
