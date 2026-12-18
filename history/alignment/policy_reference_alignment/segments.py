"""Independent same-order 5k runs with a durable, bit-exact cold midpoint."""
import json
import os
import subprocess
from time import perf_counter,sleep
import numpy as np
import torch
from v6.data import Windows
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load
from . import core
from .common import BASE,ROOT,ASSETS,ARMS,checked as qualification_plan,read,write,sha,digest,done,snapshot,save_checked


def checked(arm):
    q=qualification_plan(arm);p=read(BASE/'training_plans'/f'{arm}.json')
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['qualification_plan']==q['identity_sha256'] and p['condition']==arm
    for name,value in p['sources'].items():assert sha(ROOT/name)==value,name
    return p


def coverage_from(ds,saved):
    ds.coverage=set(saved['coverage']['windows']);ds.episodes_used=set(saved['coverage']['episodes'])


def validated(runtime,opt,teacher,p,path):
    before=core.digest_state(core.state(runtime,opt))
    result=core.validation(runtime,teacher,p)
    assert core.digest_state(core.state(runtime,opt))==before
    assert core.reference_fingerprint(runtime)==p['initialization']['fingerprint']
    write(path,result)


def run(arm):
    assert arm in ARMS;p=checked(arm)
    audited=read(BASE/'qualification_verified.json');done(audited['audit_job'])
    assert audited['both_arms_passed'] and audited['training_plans'][arm]==p['identity_sha256']
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    assert 'H100' in torch.cuda.get_device_name().upper()
    job=os.environ['SLURM_JOB_ID'];attempt=int(os.environ.get('SLURM_RESTART_COUNT','0'))
    marker=BASE/'segmentation'/f'{arm}_{job}.json';phase=2 if marker.exists() else 1
    assert attempt>=phase-1
    out=BASE/'training'/arm/f'GPU_{job}_attempt_{attempt}';out.mkdir(parents=True)
    snapshot(out,p)
    runtime,opt=core.restore(out/'runtime',p)
    # Frozen teacher is available only for comparable offline validation and the
    # aligned arm's training loss. It is never registered in the acting policy.
    teacher=core.CurrentTeacher();train_teacher=teacher if p['alignment_weight'] else None
    ds=Windows('train');boundary=None
    if phase==1:
        validated(runtime,opt,teacher,p,out/'validation_10000.json')
        point=audited['results'][arm]
        saved=load(point['checkpoint'],runtime,qualification_plan(arm),opt)
        assert saved['step']==10016 and fingerprint(runtime.model)==point['checkpoint_fingerprint']
        coverage_from(ds,saved)
        validated(runtime,opt,teacher,p,out/'validation_10016.json')
        begin,end=16,2500
    else:
        boundary=read(marker)
        assert boundary['plan']==p['identity_sha256'] and boundary['job']==job
        assert sha(boundary['segment_receipt'])==boundary['segment_receipt_sha256']
        saved=load(boundary['checkpoint'],runtime,p,opt)
        assert saved['step']==12500;coverage_from(ds,saved)
        assert core.digest_state(core.state(runtime,opt))==boundary['full_training_state_sha256']
        current=Windows('validation').get(0)['current']
        np.testing.assert_array_equal(runtime.predict_action(current,81),np.asarray(boundary['physical_action']))
        assert core.digest_state(core.state(runtime,opt))==boundary['full_training_state_sha256']
        assert core.reference_fingerprint(runtime)==p['initialization']['fingerprint']
        begin,end=2500,5000
    seconds=[]
    with (out/'updates.jsonl').open('x',buffering=1) as stream:
        for ordinal in range(begin,end):
            tick=perf_counter()
            rec=core.update(runtime,opt,ds,p['schedule'][ordinal],p['alignment_weight'],train_teacher)
            torch.cuda.synchronize();duration=perf_counter()-tick;seconds.append(duration)
            if phase==2 and ordinal==begin:
                assert rec==boundary['next_update_probe']['record']
                assert core.digest_state(core.state(runtime,opt))==boundary['next_update_probe']['full_state_sha256']
                write(out/'cold_next_update_verified.json',dict(step=rec['step'],full_parameters_optimizer_rng_exact=True,
                  fixed_reference_fingerprint=core.reference_fingerprint(runtime),loss_record_exact=True))
            stream.write(json.dumps(dict(rec,update_seconds=duration))+'\n')
            step=rec['step']
            if step%50==0:
                write(BASE/f'{arm}_training_status.json',dict(job=job,attempt=attempt,segment=phase,status='running',
                  step=step,retained_new_updates=step-10000,latest_update=rec,teacher_cost=teacher.cost()))
                print('PAIRED_REFERENCE_ACTUAL_UPDATE',arm,step,rec['action'],rec['reference_loss'],rec['auxiliary'],flush=True)
            if step in (11000,12500,15000):validated(runtime,opt,teacher,p,out/f'validation_{step}.json')
    assert len(seconds)==end-begin
    retained=ds.coverage_report()
    receipt=save_checked(ASSETS/'training'/arm/f'checkpoint_{10000+end}.pt.gz',runtime,opt,10000+end,retained,p)
    saved_digest=core.digest_state(core.state(runtime,opt));fp=fingerprint(runtime.model)
    current=Windows('validation').get(0)['current'];action=runtime.predict_action(current,81)
    assert core.digest_state(core.state(runtime,opt))==saved_digest
    probe=None
    if phase==1:
        rec=core.update(runtime,opt,ds,p['schedule'][2500],p['alignment_weight'],train_teacher)
        probe=dict(record=rec,full_state_sha256=core.digest_state(core.state(runtime,opt)),discarded=True)
    coverage_from(ds,load(receipt,runtime,p,opt))
    assert core.digest_state(core.state(runtime,opt))==saved_digest
    np.testing.assert_array_equal(action,runtime.predict_action(current,81))
    assert runtime.model.action_model.routing_trace==list(range(8))*4 and runtime.model.action_model._memories is None
    assert core.reference_fingerprint(runtime)==p['initialization']['fingerprint']
    report=dict(job=job,attempt=attempt,segment=phase,arm=arm,plan=p['identity_sha256'],
      begin_update_offset=begin,end_update_offset=end,step=10000+end,retained_main_updates=len(seconds),
      discarded_probe_calls=int(phase==1),checkpoint=receipt,fingerprint=fp,coverage=retained,
      full_training_state_sha256=saved_digest,physical_action=action.tolist(),physical_action_dtype=str(action.dtype),
      full_optimizer_rng_parameter_restore=True,physical_action_restore_exact=True,
      fixed_reference_fingerprint=core.reference_fingerprint(runtime),teacher_cost=teacher.cost(),
      update_seconds=seconds,updates_path=str(out/'updates.jsonl'),updates_sha256=sha(out/'updates.jsonl'),new_rollouts=0)
    write(out/'completed.json',report)
    if phase==1:
        write(marker,dict(report,segment_receipt=str(out/'completed.json'),
          segment_receipt_sha256=sha(out/'completed.json'),next_update_probe=probe))
        write(BASE/f'{arm}_training_status.json',dict(job=job,status='segment1_completed_requeue_requested',step=12500))
        print('PAIRED_BOUNDARY_DURABLE_SELF_REQUEUE',arm,job,flush=True)
        subprocess.run(['scontrol','requeue',job],check=True)
        while True:sleep(2)
    assert retained['unique_episodes']==308 and retained['unique_windows']==4880
    first=read(boundary['segment_receipt']);combined=out/'all_main_updates.jsonl'
    combined.write_text(Path(first['updates_path']).read_text()+Path(report['updates_path']).read_text())
    final=dict(job=job,arm=arm,plan=p['identity_sha256'],step=15000,newly_retained_updates_including_qualification=5000,
      checkpoint=receipt,fingerprint=fp,coverage=retained,full_optimizer_rng_parameter_restore=True,
      cold_boundary_next_update_exact=True,physical_action_restore_exact=True,
      fixed_reference_fingerprint=core.reference_fingerprint(runtime),new_rollouts=0,
      validation=str(out/'validation_15000.json'),updates_path=str(combined),updates_sha256=sha(combined),
      teacher_cost_by_segment=[first['teacher_cost'],report['teacher_cost']],
      segments=[dict(path=boundary['segment_receipt'],sha256=boundary['segment_receipt_sha256']),
                dict(path=str(out/'completed.json'),sha256=sha(out/'completed.json'))])
    write(out/'final_completed.json',final)
    write(BASE/f'{arm}_training_gpu_completed.json',dict(path=str(out/'final_completed.json'),sha256=sha(out/'final_completed.json'),job=job))
    write(BASE/f'{arm}_training_status.json',dict(job=job,status='gpu_completed_cpu_audit_pending',step=15000))


from pathlib import Path
