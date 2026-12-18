"""Observe explicit live Slurm handles and complete JSON log lines, never submit.

No policy/model, teacher, optimizer, GPU or simulator is constructed here.
"""
from pathlib import Path
import hashlib
import json
import subprocess
from v33.common import ROOT,SHARED,now,digest,write

BASE=ROOT/'alignment/v107_action_key_main'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v107_action_key_main'


def last_complete_row(path):
    if not path.exists():return None
    with path.open('rb') as stream:
        stream.seek(0,2);size=stream.tell();start=max(0,size-16384)
        stream.seek(start);lines=stream.read().split(b'\n')
    # The first fragment may begin in a line, and the final fragment may be an
    # in-flight write. Neither is evidence of a completed update.
    candidates=lines[:-1]
    if start:candidates=candidates[1:]
    return next((json.loads(line) for line in reversed(candidates) if line),None)


def main():
    jobs=json.loads((BASE/'jobs.json').read_text());p=json.loads((BASE/'plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    handles=jobs['valid_execution_handles_by_arm']
    ids=list(dict.fromkeys([value['slurm_handle'] for value in handles.values()]+[jobs['verification_CPU_job']]))
    queue=subprocess.check_output(['squeue','-r','-j',','.join(ids),'-h','-o','%i|%T|%M|%R'],text=True)
    live={r.split('|')[0]:r.split('|') for r in queue.splitlines()}
    arms={}
    for arm,handle in handles.items():
        row=live.get(handle['slurm_handle']);state=row[1] if row else None
        if state is None:
            raw=subprocess.check_output(['sacct','-j',handle['raw_job'],'-X','-nP','-o','JobIDRaw,State,ExitCode'],text=True)
            found=[s.split('|') for s in raw.splitlines() if s.split('|')[0]==handle['raw_job']]
            state=found[0][1] if len(found)==1 else 'UNKNOWN_INSPECT_ACCOUNTING'
        out=ASSETS/arm/('GPU_'+handle['raw_job'])
        prefix=json.loads((out/'cold_prefix16.json').read_text()) if (out/'cold_prefix16.json').exists() else None
        last=last_complete_row(out/'updates.jsonl')
        runtime_path=BASE/(arm+'_status.json')
        runtime=json.loads(runtime_path.read_text()) if runtime_path.exists() else {}
        phase=runtime.get('phase',runtime.get('status')) if runtime.get('GPU_job')==handle['raw_job'] else ('preflight_or_staging' if state=='RUNNING' else state)
        reported_phase=phase
        # The trainer reports every100updates. A newer complete update line
        # proves it has already returned from the previously reported check.
        if (state=='RUNNING' and last is not None and runtime.get('GPU_job')==handle['raw_job']
                and last['step']>runtime.get('step',last['step'])
                and phase in ['validation_short','validation_full','full_checkpoint_restore']):
            phase='training'
        value=dict(**handle,slurm_state=state,phase=phase,
            last_reported_status_phase=reported_phase,last_reported_status_step=runtime.get('step'),
            last_logged_total_step=last['step'] if last else (16 if prefix else None),
            added_retained_main_updates=last['step']-16 if last else 0,
            cold_prefix16_passed=bool(prefix and prefix['cold_next_update_twice_exact']),
            cold_prefix16_source=str(out/'cold_prefix16.json') if prefix else None,
            cold_prefix16_sha256=hashlib.sha256((out/'cold_prefix16.json').read_bytes()).hexdigest() if prefix else None,
            last_update=last,new_rollouts=0)
        val=out/'validation_full_00000.json'
        if val.exists():
            v=json.loads(val.read_text());value['actual_C0_validation']=dict(windows=v['windows'],episodes=v['episodes'],action_FM=v['mean_action_loss'],own_auxiliary_KL=v['mean_auxiliary_loss'])
        else:value['actual_C0_validation']=None
        arms[arm]=value
    result=dict(utc=now(),status='live_observation_not_completed_training_or_control_result',
        plan_sha256=p['identity_sha256'],jobs=jobs,queue_snapshot=queue.splitlines(),arms=arms,
        original_none_failure=dict(raw_job='7177018',state='FAILED1:0',retained_updates=0,allocated_GPU_seconds=424),
        diagnostic_amendment_disposition=str(BASE/'runtime_recovery/masked_diagnostic_review/original_disposition.json'),
        new_rollouts=0,control_benefit='unmeasured',goal_status='active',
        monitor_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write(BASE/'live_progress.json',result)
    startup_ready=all(v['cold_prefix16_passed'] and v['actual_C0_validation'] is not None for v in arms.values())
    if startup_ready:
        assert len({v['actual_C0_validation']['action_FM'] for v in arms.values()})==1
        assert all(v['actual_C0_validation']['windows']==142 and v['actual_C0_validation']['episodes']==71 for v in arms.values())
    write(BASE/'actual_valid_execution_startup.json',dict(utc=result['utc'],
        status='all_current_valid_handles_C0_and_cold16_verified' if startup_ready else 'awaiting_actual_current_handles_C0_and_cold16',
        arms={a:{k:v[k] for k in ['raw_job','slurm_state','actual_C0_validation','cold_prefix16_passed','cold_prefix16_source','cold_prefix16_sha256']} for a,v in arms.items()},
        previous_actual_main_startup_all3_is_historical=True,new_rollouts=0))
    run_lines=['status: '+('all_current_valid_handles_actually_training_not_completed' if startup_ready else 'awaiting_current_execution_startup_checks'),
        'per_arm_total_target_steps: 20000','new_rollouts: 0','verification_CPU_job: "'+jobs['verification_CPU_job']+'"',
        'all_current_valid_handles_C0_and_coldprefix_checks_passed: '+str(startup_ready).lower()]
    for arm,v in arms.items():
        run_lines += ['GPU_'+arm+'_valid: "'+v['raw_job']+'"','GPU_'+arm+'_state: '+v['slurm_state']]
    run_lines += ['original_teacher_discarded_logged_updates: 4872','original_teacher_allocated_GPU_seconds: 8317',
        'original_none_failed_before_updates_GPU_seconds: 424','replacement_future_failed_before_updates_GPU_seconds: 34',
        'failed_32_continuation: false','new_control_benefit: unmeasured']
    (BASE/'RUN_PLAN.yaml').write_text('\n'.join(run_lines)+'\n')
    lines=['# Live execution observation','',result['utc'],
        '', '| Method | Slurm state | Phase | Last logged total step | Added retained updates |',
        '|---|---|---|---:|---:|']
    for arm,v in arms.items():
        step=v['last_logged_total_step']
        lines.append('| '+arm+' | '+v['slurm_state']+' | '+str(v['phase'])+' | '+('not yet loaded' if step is None else str(step))+' | '+str(v['added_retained_main_updates'])+' |')
    lines+=['','Each total20000 includes its own qualified16prefix. Main not completed; no new rollout scores.',
        'Originalnone7177018failedbeforeupdates (424GPUseconds); replacementnone7177286 is independent same-plan recovery. Full error retained in runtime_recovery/.',
        'CPU7176964 waits all3 current valid execution handles, then strictly requires all3completed-model receipts.',
        'Originalteacherjobs were stopped before firstmilestone for a CPU-reproduced masked-target diagnostic assertion. Their original logs, discarded updates and8317allocatedGPUseconds are preserved in runtime_recovery/masked_diagnostic_review/original_disposition.json.',
        'Replacementteacherjobs are gated by CPU7178524 and preserve original driver/loss/data/optimizer/20000budget, with a separately hashed diagnostic-only amendment. No failed32 continuation. Never restart due observationtimeout.']
    (BASE/'STATUS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(utc=result['utc'],arms={a:{k:v[k] for k in ['slurm_state','phase','last_logged_total_step','added_retained_main_updates']} for a,v in arms.items()}),indent=2))


if __name__=='__main__':main()
