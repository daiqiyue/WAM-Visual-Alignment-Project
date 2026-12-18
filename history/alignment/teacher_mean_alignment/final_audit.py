"""Verify the complete20k clean schedule, permanent snapshots and final state."""
import argparse
import gzip
import json
import math
import os
from pathlib import Path

import torch

from native_kv_weight_followup.state_digest import digest_state
from .train import checked
from .study_common import BASE,ARMS,read,write,sha,done


def checkpoint(receipt,plan,step,optimizer):
    path=Path(receipt['path'])
    assert path.stat().st_size==receipt['bytes'] and sha(path)==receipt['sha256']
    with gzip.open(path,'rb') as stream:state=torch.load(stream,map_location='cpu',weights_only=False)
    assert state['plan_sha256']==plan['identity_sha256'] and state['sources']==plan['sources']
    assert state['step']==step and state['exact_training_resume_available']==optimizer
    assert len(state['parameters'])==336 and sum(t.numel() for t in state['parameters'].values())==8160256
    assert all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in state['parameters'].values())
    assert (state['optimizer'] is not None)==optimizer
    if optimizer:
        assert len(state['optimizer']['state'])==336
        assert all(value[k].dtype==torch.float32 and torch.isfinite(value[k]).all()
            for value in state['optimizer']['state'].values() for k in ('exp_avg','exp_avg_sq'))
    return state


def main():
    parser=argparse.ArgumentParser();parser.add_argument('arm',choices=ARMS);arm=parser.parse_args().arm
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and os.environ['SLURM_JOB_ID'].isdecimal()
    p=checked(arm);ptr=read(BASE/f'{arm}_TRAINING_COMPLETED.json');done(ptr['job'])
    assert sha(ptr['path'])==ptr['sha256'];r=read(ptr['path'])
    assert r['plan']==p['identity_sha256'] and r['new_retained_updates_including_qualification']==20000 and r['step']==30000
    assert r['fixed_reference_fingerprint']==p['initialization']['fingerprint']
    assert r['full_optimizer_RNG_restore_exact'] and r['cold_all_boundaries_next_update_exact']
    qp=read(r['qualification']['path'])
    assert sha(r['qualification']['path'])==r['qualification']['sha256'];q=qp['results'][arm]
    assert sha(q['updates_path'])==q['updates_sha256']
    rows=[json.loads(line) for line in Path(q['updates_path']).read_text().splitlines()]
    validation=[];last=16;permanent=[]
    for ordinal,receipt in enumerate(r['segments']):
        assert sha(receipt['path'])==receipt['sha256'];segment=read(receipt['path'])
        assert segment['arm']==arm and segment['plan']==p['identity_sha256'] and segment['job']==r['job']
        assert segment['begin_update_offset']==last and segment['end_update_offset']==p['allocation_boundaries'][ordinal]
        assert segment['retained_main_updates']==segment['end_update_offset']-last
        assert segment['hot_restore_and_physical_action_exact'] and segment['fixed_reference_fingerprint']==p['initialization']['fingerprint']
        if ordinal:
            assert segment['cold_previous_boundary_exact']
            proof=read(Path(receipt['path']).parent/'cold_next_update_verified.json')
            assert proof['full_state_and_loss_record_exact'] and proof['step']==10001+last
        assert sha(segment['updates_path'])==segment['updates_sha256']
        chunk=[json.loads(line) for line in Path(segment['updates_path']).read_text().splitlines()]
        assert len(chunk)==segment['retained_main_updates'];rows+=chunk
        for point in segment['validation_files']:
            assert sha(point['path'])==point['sha256'];val=read(point['path'])
            assert len(val['windows'])==142 and val['episodes']==71
            validation.append(point)
        snap=segment['bundle']['permanent']
        if snap is not None:permanent.append((snap,10000+segment['end_update_offset']))
        last=segment['end_update_offset']
    assert last==20000 and len(rows)==20000 and len(r['segments'])==len(p['allocation_boundaries'])
    offsets=[int(Path(point['path']).stem.split('_')[-1])-10000 for point in validation]
    assert sorted(offsets)==sorted([0,16]+p['validation_offsets'])
    for row,spec in zip(rows,p['schedule'],strict=True):
        assert row['step']==spec['index']+1 and row['key']==spec['reference']['key']
        assert row['mode']==p['mode'] and row['mean_weight']==p['mean_weight'] and row['reference_weight']==1.
        assert math.isfinite(row['action']) and math.isfinite(row['reference_loss']) and math.isfinite(row['gradient_norm'])
        assert (row['mean_loss'] is None)==(p['mode']=='none')
        if row['mean_loss'] is not None:assert math.isfinite(row['mean_loss'])
        assert (row['video'] is not None)==spec['future_video_all_valid']
    assert sum(row['video'] is not None for row in rows)==19384
    assert r['coverage']['unique_windows']==20000 and r['coverage']['unique_episodes']==308
    assert set(r['coverage']['windows'])=={s['reference']['key'] for s in p['schedule']}
    assert len(permanent)==3 and [step for _,step in permanent]==[15000,20000,30000]
    for receipt,step in permanent:
        state=checkpoint(receipt,p,step,step==30000)
        if step==30000:
            assert digest_state(dict(parameters=state['parameters'],optimizer=state['optimizer'],rng=state['rng']))==r['full_state_sha256']
        del state
    # Qualification16 remains as a permanent weights-only snapshot even after
    # the explicitly temporary full recovery lease has advanced.
    from .study_common import checked as qplan
    del_state=checkpoint(q['bundle']['permanent'],qplan(arm),10016,False);del del_state
    job=os.environ['SLURM_JOB_ID'];out=BASE/('final_CPU_'+job);out.mkdir()
    result=dict(status='completed_independent_full20k_CPU_audit',CPU_job=job,GPU_job=ptr['job'],arm=arm,
        plan=p['identity_sha256'],result=r,full20000_schedule_exact=True,unique_clean_windows=20000,
        train_episodes=308,validation_episodes_used_for_training=0,video_updates=19384,
        all_FP32_permanent_weights_verified=True,final_full_AdamW_RNG_digest_verified=True,
        permanent_intermediate_optimizer_available=False,validation=validation,new_rollouts=0)
    write(out/'completed.json',result)
    write(BASE/f'{arm}_TRAINING_VERIFIED.json',dict(path=str(out/'completed.json'),sha256=sha(out/'completed.json'),job=job))
    print('FULL_CLEAN20K_THREE_MEAN_ARM_VERIFIED',arm,flush=True)


if __name__=='__main__':main()
