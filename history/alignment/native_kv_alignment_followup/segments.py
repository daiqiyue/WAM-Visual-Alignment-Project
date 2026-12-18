"""Execute the locked 5,000 updates in two allocations with exact cold resume.

The original update, seeds, schedule, validation and checkpoint implementation
are reused. One extra update at the boundary is discarded and replayed to check
the complete parameter/AdamW/RNG state across actual Slurm allocations.
"""

import json
import os
from pathlib import Path
import subprocess
from time import perf_counter, sleep

import numpy as np
import torch

from v6.data import Windows
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load

from .common import (ARMS, ASSETS, BASE, ROOT, START, QUALIFY, UPDATES,
                     checked as original_plan, digest, done, read, sha, snapshot, write)
from .state_digest import digest_state
from .training import restore, save_checked, state, validation
from .update import CurrentTeacher, update


PLAN = BASE/'segmented_plan.json'
SEG = BASE/'segmentation'
MID = 2500


def checked():
    old = original_plan()
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k:v for k,v in p.items() if k != 'identity_sha256'})
    assert p['segmentation']['original_plan'] == old['identity_sha256']
    for k,v in old.items():
        if k not in ('sources','identity_sha256'):
            assert p[k] == v, k
    assert all(p['sources'][name] == value for name,value in old['sources'].items())
    for name,value in p['sources'].items():
        assert sha(ROOT/name) == value, name
    return p


def coverage_from(data, saved):
    data.coverage = set(saved['coverage']['windows'])
    data.episodes_used = set(saved['coverage']['episodes'])


def validated(runtime,opt,teacher,p,path):
    before = digest_state(state(runtime,opt))
    result = validation(runtime,teacher,p)
    assert digest_state(state(runtime,opt)) == before, 'validation changed training state'
    write(path,result)
    return result


def run():
    p = checked()
    audited = read(BASE/'qualification_verified.json')
    done(audited['audit_job'])
    assert audited['both_arms_passed'] and audited['plan'] == original_plan()['identity_sha256']
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    assert 'H100' in torch.cuda.get_device_name().upper()
    job = os.environ['SLURM_JOB_ID']
    attempt = int(os.environ.get('SLURM_RESTART_COUNT','0'))
    marker = SEG/('boundary_'+job+'.json')
    phase = 2 if marker.exists() else 1
    assert attempt >= phase-1
    out = BASE/'training'/f'GPU_{job}_attempt_{attempt}'
    out.mkdir(parents=True)
    snapshot(out,p)
    runtime,opt = restore(out/'runtime',p)
    teacher = CurrentTeacher()
    data = Windows('train')
    if phase == 1:
        validated(runtime,opt,teacher,p,out/'validation_10000.json')
        point = audited['results'][ARMS[1]]
        saved = load(point['checkpoint'],runtime,original_plan(),opt)
        assert saved['step'] == START+QUALIFY
        assert fingerprint(runtime.model) == point['checkpoint_fingerprint']
        coverage_from(data,saved)
        validated(runtime,opt,teacher,p,out/'validation_10016.json')
        begin,end = QUALIFY,MID
        boundary = None
    else:
        boundary = read(marker)
        assert boundary['plan'] == p['identity_sha256'] and boundary['job'] == job
        assert sha(boundary['segment_receipt']) == boundary['segment_receipt_sha256']
        saved = load(boundary['checkpoint'],runtime,p,opt)
        assert saved['step'] == START+MID
        coverage_from(data,saved)
        assert digest_state(state(runtime,opt)) == boundary['full_training_state_sha256']
        current = Windows('validation').get(0)['current']
        np.testing.assert_array_equal(runtime.predict_action(current,81),np.asarray(boundary['physical_action']))
        assert digest_state(state(runtime,opt)) == boundary['full_training_state_sha256']
        begin,end = MID,UPDATES
    seconds = []
    with (out/'updates.jsonl').open('x',buffering=1) as stream:
        for ordinal in range(begin,end):
            tick = perf_counter()
            record = update(runtime,opt,data,p['schedule'][ordinal],p['alignment_weight'],teacher,
                            diagnostic=phase==1 and ordinal==begin)
            torch.cuda.synchronize()
            duration = perf_counter()-tick
            if phase == 2 and ordinal == begin:
                assert record == boundary['next_update_probe']['record']
                assert digest_state(state(runtime,opt)) == boundary['next_update_probe']['full_state_sha256']
                write(out/'cold_next_update_verified.json',dict(step=record['step'],
                      full_parameters_optimizer_rng_exact=True,loss_record_exact=True,
                      fresh_teacher=True,boundary_checkpoint=boundary['checkpoint']['sha256'],
                      full_state_sha256=boundary['next_update_probe']['full_state_sha256']))
            seconds.append(duration)
            stream.write(json.dumps(dict(record,update_seconds=duration))+'\n')
            step = record['step']
            if step % 50 == 0:
                write(BASE/'training_status.json',dict(job=job,attempt=attempt,segment=phase,
                      status='running',step=step,retained_new_updates=step-START,
                      latest_update=record,teacher_cost=teacher.cost()))
                print('JOINT_KV_ACTUAL_UPDATE',step,record['action'],record['auxiliary'],flush=True)
            if step in (11000,12500,15000):
                validated(runtime,opt,teacher,p,out/f'validation_{step}.json')
    assert len(seconds) == end-begin
    assert all(not param.requires_grad for param in teacher.original.model.parameters())
    retained_coverage = data.coverage_report()
    receipt = save_checked(ASSETS/'training'/f'checkpoint_{START+end}.pt.gz',runtime,opt,
                           START+end,retained_coverage,p)
    saved_digest = digest_state(state(runtime,opt))
    saved_fingerprint = fingerprint(runtime.model)
    current = Windows('validation').get(0)['current']
    saved_action = runtime.predict_action(current,81)
    assert digest_state(state(runtime,opt)) == saved_digest
    probe = None
    if phase == 1:
        record = update(runtime,opt,data,p['schedule'][MID],p['alignment_weight'],teacher)
        probe = dict(record=record,full_state_sha256=digest_state(state(runtime,opt)),discarded=True)
    loaded = load(receipt,runtime,p,opt)
    coverage_from(data,loaded)
    assert digest_state(state(runtime,opt)) == saved_digest
    np.testing.assert_array_equal(saved_action,runtime.predict_action(current,81))
    assert runtime.model.action_model.routing_trace == list(range(8))*4
    assert runtime.model.action_model._memories is None and runtime.teacher is None
    assert digest_state(state(runtime,opt)) == saved_digest
    report = dict(job=job,attempt=attempt,segment=phase,plan=p['identity_sha256'],
                  begin_update_offset=begin,end_update_offset=end,step=START+end,
                  retained_main_updates=len(seconds),discarded_probe_calls=1 if phase==1 else 0,
                  checkpoint=receipt,fingerprint=saved_fingerprint,coverage=retained_coverage,
                  full_training_state_sha256=saved_digest,physical_action=saved_action.tolist(),
                  physical_action_dtype=str(saved_action.dtype),full_optimizer_rng_parameter_restore=True,
                  physical_action_restore_exact=True,teacher_cost=teacher.cost(),
                  update_seconds=seconds,updates_path=str(out/'updates.jsonl'),
                  updates_sha256=sha(out/'updates.jsonl'),new_rollouts=0,
                  allocation_restart_count=attempt)
    write(out/'completed.json',report)
    if phase == 1:
        assert probe is not None
        write(marker,dict(report,segment_receipt=str(out/'completed.json'),
                          segment_receipt_sha256=sha(out/'completed.json'),next_update_probe=probe))
        write(BASE/'training_status.json',dict(job=job,status='segment1_completed_requeue_requested',
              step=START+MID,retained_new_updates=MID,boundary=str(marker)))
        print('EXACT_BOUNDARY_SAVED_REQUESTING_OWN_REQUEUE',job,flush=True)
        subprocess.run(['scontrol','requeue',job],check=True)
        while True:
            sleep(2)
    assert retained_coverage['unique_episodes'] == 308 and retained_coverage['unique_windows'] == 4880
    first = read(boundary['segment_receipt'])
    combined = out/'all_main_updates.jsonl'
    with combined.open('x') as stream:
        for path in (first['updates_path'],report['updates_path']):
            stream.write(Path(path).read_text())
    final = dict(job=job,plan=p['identity_sha256'],arm=ARMS[1],step=START+UPDATES,
                 newly_retained_updates_including_qualification=UPDATES,
                 main_actual_update_calls=UPDATES-QUALIFY,
                 main_discarded_probe_update_calls=1,main_total_actual_update_calls=UPDATES-QUALIFY+1,
                 checkpoint=receipt,fingerprint=saved_fingerprint,
                 full_optimizer_rng_parameter_restore=True,physical_action_restore_exact=True,
                 cold_boundary_next_update_exact=True,coverage=retained_coverage,
                 teacher_cost_by_segment=[first['teacher_cost'],report['teacher_cost']],
                 teacher_cost=dict(encoding_seconds=sum(x['teacher_cost']['encoding_seconds'] for x in [first,report]),
                                   actual_encoded_clips=sum(x['teacher_cost']['actual_encoded_clips'] for x in [first,report]),
                                   includes_discarded_boundary_probe=True,no_online_teacher=True),
                 new_rollouts=0,matched_native_reference=p['matched_native_endpoint'],
                 update_seconds=first['update_seconds']+seconds,
                 updates_path=str(combined),updates_sha256=sha(combined),
                 validation=str(out/'validation_15000.json'),
                 segments=[dict(path=boundary['segment_receipt'],sha256=boundary['segment_receipt_sha256']),
                           dict(path=str(out/'completed.json'),sha256=sha(out/'completed.json'))],
                 cold_resume_receipt=str(out/'cold_next_update_verified.json'))
    write(out/'final_completed.json',final)
    write(BASE/'training_gpu_completed.json',dict(path=str(out/'final_completed.json'),
          sha256=sha(out/'final_completed.json'),job=job))
    write(BASE/'training_status.json',dict(job=job,status='gpu_completed_cpu_audit_pending',step=START+UPDATES))


def main():
    from unittest.mock import patch
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    from v33 import common
    fields = live_allocation()
    print('NATIVE_KV_SEGMENT_AUTHENTICATED',fields['JobId'],fields['NodeList'],fields['AllocTRES'],flush=True)
    with patch.object(common,'allocation',live_allocation):
        run()


if __name__ == '__main__':
    main()
