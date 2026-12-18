"""Three independent clean20k continuations with exact cold boundary checks.

Only an independently audited16-update qualification can enter this runner.
Every requeue is requested at a predeclared saved boundary, never by a timer.
"""
import argparse
import fcntl
import gc
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter,sleep

import numpy as np
import torch

from v6.data import Windows
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load
from native_kv_weight_followup.update import CurrentTeacher
from policy_reference_alignment import core as reference
from .objective import FrozenMeanReadout
from . import training_core
from .study_common import BASE,ROOT,ARMS,checked as qualification_plan,read,write,sha,digest,done,save_bundle


def checked(arm):
    q=qualification_plan(arm);p=read(BASE/'training_plans'/f'{arm}.json')
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['qualification_plan']==q['identity_sha256'] and p['arm']==arm
    assert all(sha(ROOT/name)==value for name,value in p['sources'].items())
    return p


def observer(arm,value):
    path=BASE/f'{arm}_training_status.json';temporary=path.with_suffix('.tmp')
    with temporary.open('x') as stream:json.dump(value,stream,indent=2)
    temporary.replace(path)


def coverage_from(data,saved):
    data.coverage=set(saved['coverage']['windows'])
    data.episodes_used=set(saved['coverage']['episodes'])


def validated(runtime,opt,teacher,targeter,p,path,common=False):
    before=reference.digest_state(reference.state(runtime,opt))
    result=training_core.validation(runtime,teacher,targeter,p['validation_indices'])
    assert reference.digest_state(reference.state(runtime,opt))==before
    assert reference.reference_fingerprint(runtime)==p['initialization']['fingerprint']
    if common:
        old=read(p['common_validation']['path'])
        assert sha(p['common_validation']['path'])==p['common_validation']['sha256']
        keys=('index','key','episode','action_fm','mae','first_four')
        assert [{k:r[k] for k in keys} for r in result['windows']]==[{k:r[k] for k in keys} for r in old['windows']]
        assert all(result[k]==old[k] for k in ('action_fm','action_mae','first_four','episodes'))
        result['all142_common_action_metrics_match_archived_reference']=True
    write(path,result)


def run(arm):
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    live_allocation();p=checked(arm)
    pointer=read(BASE/'TRAINING_ADMITTED.json');done(pointer['job'])
    assert sha(pointer['path'])==pointer['sha256'];admitted=read(pointer['path'])
    assert admitted['training_plans'][arm]==p['identity_sha256']
    qpointer=read(BASE/'QUALIFICATION_VERIFIED.json');done(qpointer['job'])
    assert sha(qpointer['path'])==qpointer['sha256'];qualification=read(qpointer['path'])
    assert qualification['all_three_arms_passed']
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.cuda.reset_peak_memory_stats()
    job=os.environ['SLURM_JOB_ID'];attempt=int(os.environ.get('SLURM_RESTART_COUNT','0'))
    marker=BASE/f'{arm}_resume.json'
    lock=(BASE/f'{arm}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (BASE/f'{arm}_TRAINING_COMPLETED.json').exists()
    out=BASE/'training'/arm/f'GPU_{job}_attempt_{attempt}';out.mkdir(parents=True)
    write(out/'plan_at_execution.json',p)
    runtime,opt=reference.restore(out/'runtime',p)
    assert all(g['lr']==1e-5 and tuple(g['betas'])==(.9,.95) and g['weight_decay']==1e-8 for g in opt.param_groups)
    targeter=FrozenMeanReadout(p['readout'],'cuda');teacher=CurrentTeacher()
    active_teacher=teacher if p['mode']=='teacher_mean' else None
    data=Windows('train');fixture=Windows('validation').get(0)['current'];boundary=None
    history=[];validation_files=[]
    if not marker.exists():
        assert attempt==0
        validated(runtime,opt,teacher,targeter,p,out/'validation_10000.json',common=True)
        validation_files.append(str(out/'validation_10000.json'))
        point=qualification['results'][arm]
        saved=load(point['bundle']['recovery'],runtime,qualification_plan(arm),opt)
        assert saved['step']==10016 and fingerprint(runtime.model)==point['checkpoint_fingerprint']
        assert reference.digest_state(reference.state(runtime,opt))==point['full_state_sha256']
        coverage_from(data,saved);previous=point['bundle']['recovery'];begin=16
        validated(runtime,opt,teacher,targeter,p,out/'validation_10016.json')
        validation_files.append(str(out/'validation_10016.json'))
    else:
        boundary=read(marker)
        assert boundary['job']==job and boundary['plan']==p['identity_sha256'] and boundary['next_attempt']==attempt
        assert sha(boundary['segment']['path'])==boundary['segment']['sha256']
        history=boundary['history'];assert history[-1]==boundary['segment']
        previous=boundary['checkpoint'];saved=load(previous,runtime,p,opt)
        begin=boundary['end_update_offset'];assert saved['step']==10000+begin
        coverage_from(data,saved)
        assert reference.digest_state(reference.state(runtime,opt))==boundary['full_state_sha256']
        np.testing.assert_array_equal(runtime.predict_action(fixture,81),np.asarray(boundary['physical_action']))
        assert reference.digest_state(reference.state(runtime,opt))==boundary['full_state_sha256']
        assert reference.reference_fingerprint(runtime)==p['initialization']['fingerprint']
    end=next(b for b in p['allocation_boundaries'] if b>begin)
    assert end-begin<=2000
    times=[];before_training_teacher=teacher.cost()
    with (out/'updates.jsonl').open('x',buffering=1) as stream:
        for ordinal in range(begin,end):
            tick=perf_counter()
            record=training_core.update(runtime,opt,data,p['schedule'][ordinal],p['mode'],p['mean_weight'],targeter,active_teacher)
            torch.cuda.synchronize();duration=perf_counter()-tick;times.append(duration)
            if boundary is not None and ordinal==begin:
                assert record==boundary['next_update_probe']['record']
                assert reference.digest_state(reference.state(runtime,opt))==boundary['next_update_probe']['full_state_sha256']
                write(out/'cold_next_update_verified.json',dict(step=record['step'],full_state_and_loss_record_exact=True))
            stream.write(json.dumps(dict(record,update_seconds=duration))+'\n')
            offset=ordinal+1
            if offset%50==0:
                observer(arm,dict(job=job,attempt=attempt,status='running',step=record['step'],retained_new_updates=offset,latest_update=record))
                print('CLEAN_DENSE_MEAN_UPDATE',arm,record['step'],record['action'],record['reference_loss'],record['mean_loss'],flush=True)
            if offset in p['validation_offsets']:
                path=out/f'validation_{10000+offset}.json'
                validated(runtime,opt,teacher,targeter,p,path);validation_files.append(str(path))
    retained=data.coverage_report()
    assert retained['unique_windows']==end and len(times)==end-begin
    final=end==20000
    bundle=save_bundle(arm,runtime,opt,10000+end,retained,p,previous=previous,
        weights_snapshot=end in (5000,10000),final=final)
    saved_state=reference.digest_state(reference.state(runtime,opt));fp=fingerprint(runtime.model)
    physical=runtime.predict_action(fixture,81)
    assert physical.shape==(8,7) and np.isfinite(physical).all()
    assert reference.digest_state(reference.state(runtime,opt))==saved_state
    probe=None
    if not final:
        record=training_core.update(runtime,opt,data,p['schedule'][end],p['mode'],p['mean_weight'],targeter,active_teacher)
        probe=dict(record=record,full_state_sha256=reference.digest_state(reference.state(runtime,opt)),discarded=True)
    coverage_from(data,load(bundle['recovery'],runtime,p,opt))
    assert reference.digest_state(reference.state(runtime,opt))==saved_state
    np.testing.assert_array_equal(physical,runtime.predict_action(fixture,81))
    assert reference.reference_fingerprint(runtime)==p['initialization']['fingerprint']
    assert runtime.teacher is None and runtime.model.action_model._memories is None
    segment=dict(job=job,attempt=attempt,arm=arm,plan=p['identity_sha256'],
        begin_update_offset=begin,end_update_offset=end,step=10000+end,retained_main_updates=len(times),
        discarded_probe_updates=int(not final),bundle=bundle,coverage=retained,fingerprint=fp,
        full_state_sha256=saved_state,physical_action=physical.tolist(),physical_action_dtype=str(physical.dtype),
        hot_restore_and_physical_action_exact=True,cold_previous_boundary_exact=boundary is not None,
        fixed_reference_fingerprint=reference.reference_fingerprint(runtime),
        teacher_cost_before_segment_training=before_training_teacher,teacher_cost_after_segment=teacher.cost(),
        peak_Torch_allocated_bytes=torch.cuda.max_memory_allocated(),peak_Torch_reserved_bytes=torch.cuda.max_memory_reserved(),
        peak_scope='Whole allocation incl clean validation teacher; excludes renderer/driver. Not inference-only peak.',
        retained_update_seconds=times,validation_files=[dict(path=f,sha256=sha(f)) for f in validation_files],
        updates_path=str(out/'updates.jsonl'),updates_sha256=sha(out/'updates.jsonl'),new_rollouts=0)
    write(out/'completed.json',segment)
    this=dict(path=str(out/'completed.json'),sha256=sha(out/'completed.json'));history.append(this)
    if not final:
        next_marker=dict(job=job,arm=arm,plan=p['identity_sha256'],next_attempt=attempt+1,
            end_update_offset=end,segment=this,history=history,checkpoint=bundle['recovery'],
            full_state_sha256=saved_state,physical_action=physical.tolist(),next_update_probe=probe)
        temp=marker.with_suffix('.tmp');write(temp,next_marker);temp.replace(marker)
        observer(arm,dict(job=job,status='saved_boundary_self_requeue_requested',step=10000+end,retained_new_updates=end))
        print('CLEAN_DENSE_MEAN_SAVED_SELF_REQUEUE',arm,job,end,flush=True)
        reference.dispose(runtime);del runtime,opt,teacher,targeter;gc.collect();torch.cuda.empty_cache()
        subprocess.run(['scontrol','requeue',job],check=True)
        while True:sleep(2)
    assert retained['unique_episodes']==308 and retained['unique_windows']==20000
    final_result=dict(job=job,arm=arm,plan=p['identity_sha256'],step=30000,
        new_retained_updates_including_qualification=20000,checkpoint=bundle['permanent'],
        fingerprint=fp,coverage=retained,segments=history,qualification=qpointer,
        fixed_reference_fingerprint=reference.reference_fingerprint(runtime),
        full_state_sha256=saved_state,full_optimizer_RNG_restore_exact=True,
        cold_all_boundaries_next_update_exact=True,physical_action_restore_exact=True,
        final_checkpoint_preselected_before_new_evaluation=True,new_rollouts=0)
    write(out/'final_completed.json',final_result)
    write(BASE/f'{arm}_TRAINING_COMPLETED.json',dict(path=str(out/'final_completed.json'),sha256=sha(out/'final_completed.json'),job=job))
    observer(arm,dict(job=job,status='completed_GPU_independent_CPU_audit_pending',step=30000,retained_new_updates=20000))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('arm',choices=ARMS)
    run(parser.parse_args().arm)
