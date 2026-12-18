"""Completed-model CPU audit, no partial or resource-yield success claims."""
import gzip
import hashlib
import json
import os
from pathlib import Path
from v33.common import ROOT, sha, write, now
from .common import BASE, plan
from .helpers import select_checkpoint
from .accounting import aggregate


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    p=plan();results=[]
    for arm in p['arms']:
        pointer=json.loads((BASE/(arm+'_completed.json')).read_text())
        assert sha(pointer['result'])==pointer['sha256']
        r=json.loads(Path(pointer['result']).read_text())
        assert r['status']=='completed_action_key20000_GPU_pending_CPU' and r['updates']==20000
        assert r['arm']==arm and r['plan_sha256']==p['identity_sha256']
        assert r['qualification_prefix_updates']==16 and r['new_retained_updates_after_qualification']==19984
        assert r['cold_prefix16']['cold_next_update_twice_exact']
        assert r['coverage']['unique_episodes']==308 and r['coverage']['unique_windows']==p['planned_coverage']['windows']
        milestones=[c for c in r['checkpoints'] if c['role']=='milestone']
        assert {c['step'] for c in milestones}==set(p['save_steps']) and len(milestones)==4
        for record in r['checkpoints']:
            cp=record['receipt'];assert sha(cp['path'])==cp['sha256'] and Path(cp['path']).stat().st_size==cp['bytes']
            h=hashlib.sha256();size=0
            with gzip.open(cp['path'],'rb') as stream:
                for block in iter(lambda:stream.read(8<<20),b''):h.update(block);size+=len(block)
            assert h.hexdigest()==cp['uncompressed_sha256'] and size==cp['uncompressed_bytes']
            assert cp['exact_training_resume_available'] and not cp['tensor_or_optimizer_precision_changed']
            assert record['roundtrip']['parameters_optimizer_RNG_exact'] and record['roundtrip']['physical_actions_exact']
        assert r['selected_checkpoint']==select_checkpoint(r['checkpoints'],r['validation_points'])
        for point in r['validation_points']:assert sha(point['path'])==point['sha256']
        assert r['teacher_removed_actions_exact'] and not r['online_teacher'] and r['new_rollouts']==0
        # Retained logs must cover16..19999 once, across resource continuations.
        steps=[]
        for folder in r['source_run_directories']:
            for line in (Path(folder)/'updates.jsonl').read_text().splitlines():steps.append(json.loads(line)['step'])
        assert steps==list(range(17,20001))
        assert r['teacher_accounting']==aggregate(r['teacher_allocations'])
        assert r['teacher_accounting']['actual_update_calls']['retained_training_updates']==19984
        assert r['teacher_accounting']['actual_update_calls']['cold_restore_probe']==2
        assert {row['GPU_job'] for row in r['teacher_allocations']}=={Path(folder).name.removeprefix('GPU_') for folder in r['source_run_directories']}
        logged_clips=0;logged_seconds=0.
        for folder in r['source_run_directories']:
            for line in (Path(folder)/'updates.jsonl').read_text().splitlines():
                delta=json.loads(line)['teacher_counter_delta']
                logged_clips+=delta['actual_encoded_clips'];logged_seconds+=delta['encoding_seconds']
        teacher_training=r['teacher_accounting']['categories']['retained_training_updates']
        assert teacher_training['actual_encoded_clips']==logged_clips
        assert abs(teacher_training['encoding_seconds']-logged_seconds)<1e-7
        if arm=='none':assert logged_clips==logged_seconds==0
        results.append(r)
    assert len({r['common_initial_trainables_sha256'] for r in results})==1
    assert len({r['initial_validation']['mean_action_loss'] for r in results})==1
    write(BASE/'completed.json',dict(status='completed_all3_action_key20000_GPU_CPU_verified',utc=now(),
        CPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=p['identity_sha256'],results=results,
        model_total_updates_each=20000,qualification_prefix_inside_budget=True,
        new_retained_updates_after_qualification_all3=59952,new_rollouts=0,
        control_or_OOD_gain='unmeasured',next='Review cleanvalidation, selectedcheckpoints and fullrestore; actualcleanqualification before originalOODdevelopment. No final claims.'))


if __name__=='__main__':main()
