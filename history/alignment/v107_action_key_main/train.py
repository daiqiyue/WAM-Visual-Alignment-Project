"""Matched20000 total updates, including each method's own qualified16 prefix."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import random
import subprocess
import time
import traceback
import numpy as np
import torch

from v33.common import ROOT, allocation, now, sha, write
from v34 import safe_storage
from v34.evaluation_claim import claim
from v34.verify_training import same_values
from v6.data import Windows
from v67_arps.utils import fingerprint, snapshot
from v84_head_fit.checkpoint import cpu_copy
from v92_checkpoint_io.checkpoint import load, save
from v94_parallel_predictive_evaluation.atomic_scan_recovery.scan import used_bytes
from v98_native_relation_qualification.runtime import optimizer, update
from v104_action_key_runtime.runtime import Runtime
from v104_action_key_runtime.validation import validate
from v106_action_key_qualification.qualify import state
from .common import ASSETS, BASE, plan, assert_training_allowed
from .helpers import restore_coverage, seconds, select_checkpoint
from .accounting import Ledger, aggregate, counters


def status(arm, phase, step):
    write(BASE/(arm+'_status.json'),dict(status='running',phase=phase,step=step,
          GPU_job=os.environ['SLURM_JOB_ID']))


def validation(out, rt, data, indices, step, scope, ledger):
    before = counters(rt)
    value=validate(rt,data,indices)
    ledger.add('validation',before,counters(rt))
    path=out/f'validation_{scope}_{step:05d}.json'
    write(path,value)
    return dict(step=step,scope=scope,path=str(path),sha256=sha(path),
                mean_action_loss=value['mean_action_loss'],mean_auxiliary_loss=value['mean_auxiliary_loss'])


@contextmanager
def storage_lock():
    with (BASE/'storage.lock').open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        try:yield
        finally:fcntl.flock(stream,fcntl.LOCK_UN)


def checkpoint(out, rt, opt, data, p, step, role, current):
    with storage_lock():
        # Serialize our own writers so existing main assets can safely be
        # subtracted from the original whole-main plus future-eval reserve.
        safe_storage.BASE=BASE
        remaining=max(0,p['all_new_reservation_bytes']-used_bytes(ASSETS))
        safe_storage.storage_check(remaining)
        suffix='' if role=='milestone' else '_resource_resume'
        cp=save(out/f'checkpoint_{step:05d}{suffix}.pt.gz',rt,opt,step,data.coverage_report(),p,include_optimizer=True)
        assert cp['bytes']<=p['maximum_one_checkpoint_bytes']
    expected=state(rt,opt)
    before=rt.predict_action(current,81)
    parameter=next(q for q in rt.model.parameters() if q.requires_grad)
    with torch.no_grad():parameter.add_(.01)
    next(iter(opt.state.values()))['exp_avg'].add_(.01)
    torch.rand(3,device='cuda')
    load(cp,rt,p,opt)
    assert same_values(expected,state(rt,opt))
    after=rt.predict_action(current,81)
    assert np.array_equal(before,after)
    record=dict(step=step,role=role,receipt=cp,parameter_sha256=fingerprint(rt.model),
                roundtrip=dict(passed=True,parameters_optimizer_RNG_exact=True,physical_actions_exact=True))
    write(out/f'checkpoint_{step:05d}{suffix}_receipt.json',record)
    return record


def load_prefix(rt,opt,data,qualification,qp,p):
    x=load(qualification['checkpoint'],rt,qp,opt)
    restore_coverage(data,x['coverage'])
    expected=dict(parameters=x['parameters'],optimizer=cpu_copy(x['optimizer']),rng=cpu_copy(x['rng']))
    assert same_values(expected,state(rt,opt))
    del x,expected
    # A fresh Runtime and cold caches must also reproduce the next real update.
    first=update(rt,data,16,opt,p['alignment_weight']);expected=state(rt,opt)
    x=load(qualification['checkpoint'],rt,qp,opt);restore_coverage(data,x['coverage']);del x
    second=update(rt,data,16,opt,p['alignment_weight'])
    assert first==second and same_values(expected,state(rt,opt))
    del expected
    x=load(qualification['checkpoint'],rt,qp,opt);restore_coverage(data,x['coverage']);del x
    assert rt._action_key_outputs is None
    return dict(passed=True,fresh_C0_checked=True,own16_prefix_loaded_exact=True,
                cold_parameters_optimizer_RNG_exact=True,cold_next_update_twice_exact=True,
                retained_prefix_updates=16,rolled_back_step_calls=2)


def terminal_old_job(job):
    raw=subprocess.run(['sacct','-j',str(job),'--format=JobIDRaw,State','-n','-P'],
                       capture_output=True,text=True,check=True).stdout
    rows=[s.split('|') for s in raw.splitlines() if s.split('|')[0]==str(job)]
    assert len(rows)==1 and rows[0][1] in ['COMPLETED','FAILED','TIMEOUT','CANCELLED','PREEMPTED','NODE_FAIL','OUT_OF_MEMORY'],raw
    return raw


def main():
    assert_training_allowed()
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=['none','current','future'],required=True)
    parser.add_argument('--resume',help='Explicit prior resource_yield.json only, never an observation-timeout restart')
    args=parser.parse_args();arm=args.arm
    resources=allocation();p=plan()
    deadline=time.monotonic()+seconds(resources['TimeLimit'])-seconds(resources['RunTime'])
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    ASSETS.mkdir(parents=True,exist_ok=True)
    with claim(BASE,arm,0):
        assert not (BASE/(arm+'_completed.json')).exists(),'Preserve already completed model'
        out=ASSETS/arm/('GPU_'+os.environ['SLURM_JOB_ID']);out.mkdir(parents=True,exist_ok=False);snapshot(out,p)
        random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
        status(arm,'fresh_C0_loading',0)
        rt=Runtime(out/'runtime',arm,0)
        initial=fingerprint(rt.model);assert initial==p['common_initial_trainables_sha256']
        opt=optimizer(rt);data,val=Windows('train'),Windows('validation');ledger=Ledger()
        qualification=json.loads((ROOT/p['qualification_completed']).read_text())
        qr=next(r for r in qualification['results'] if r['arm']==arm)
        qp=json.loads((ROOT/p['qualification_plan']).read_text())
        points=[];checkpoints=[];history=[];extra_guard_count=0;teacher_allocations=[]
        if args.resume:
            prior_path=Path(args.resume).resolve();assert prior_path.is_relative_to(ASSETS.resolve())
            prior=json.loads(prior_path.read_text())
            assert prior['status']=='resource_yielded_full_resume_not_completed'
            assert prior['arm']==arm and prior['plan_sha256']==p['identity_sha256']
            terminal_old_job(prior['GPU_job'])
            cp=prior['resume_checkpoint'];x=load(cp['receipt'],rt,p,opt)
            restore_coverage(data,x['coverage']);assert fingerprint(rt.model)==cp['parameter_sha256']
            del x
            start=cp['step'];points=prior['validation_points'];checkpoints=prior['checkpoints']
            history=prior['source_run_directories']+[str(out)]
            prefix=prior['cold_prefix16'];initial_validation=prior['initial_validation']
            extra_guard_count=prior['resource_guard_checkpoints_used']
            teacher_allocations=prior['teacher_allocations']
        else:
            # This is a genuine step0 C0 validation, before loading own16.
            status(arm,'full142_validation_at_actual_C0',0)
            initial_validation=validation(out,rt,val,p['full_validation_indices'],0,'full',ledger);points.append(initial_validation)
            assert fingerprint(rt.model)==initial
            before_teacher=counters(rt)
            prefix=load_prefix(rt,opt,data,qr,qp,p);start=16;history=[str(out)]
            ledger.add('cold_restore_probe',before_teacher,counters(rt),calls=2)
            write(out/'cold_prefix16.json',prefix)
        started=time.monotonic();first_retained=start
        for index in range(start,p['updates']):
            status_step=index+1
            torch.cuda.reset_peak_memory_stats();tick=time.perf_counter()
            before_teacher=counters(rt)
            row=update(rt,data,index,opt,p['alignment_weight'],diagnostic=index in [16,100,999,4999,9999,14999,19999])
            row['teacher_counter_delta']=ledger.add('retained_training_updates',before_teacher,counters(rt),calls=1)
            assert rt._action_key_outputs is None
            row.update(seconds=time.perf_counter()-tick,peak_allocated_bytes=torch.cuda.max_memory_allocated())
            with (out/'updates.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
            step=index+1
            if step%100==0 or step==17:
                status(arm,'training',step);print('PROGRESS_KEY',arm,step,row['action_loss'],row['auxiliary_KL'],flush=True)
            if step in p['full_validation_steps'] or step in p['short_validation_steps']:
                full=step in p['full_validation_steps'];scope='full' if full else 'short'
                status(arm,'validation_'+scope,step)
                v=validation(out,rt,val,p['full_validation_indices'] if full else p['short_validation_indices'],step,scope,ledger)
                points.append(v)
                if full:
                    assert v['mean_action_loss']<=p['maximum_validation_degradation_ratio']*initial_validation['mean_action_loss'],'Predeclared catastrophic clean validationFM guard'
            if step in p['save_steps']:
                status(arm,'full_checkpoint_restore',step)
                checkpoints.append(checkpoint(out,rt,opt,data,p,step,'milestone',val.get(0)['current']))
            # Resource-only early exit at a completed-update boundary. Never
            # call this a completed20000 model or a validation-selected point.
            if step<p['updates'] and deadline-time.monotonic()<p['resource_walltime_guard_seconds']:
                assert extra_guard_count<p['maximum_guard_checkpoints_per_arm']
                cp=checkpoint(out,rt,opt,data,p,step,'resource_resume_only',val.get(0)['current'])
                extra_guard_count+=1;checkpoints.append(cp)
                result=dict(status='resource_yielded_full_resume_not_completed',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],
                    arm=arm,step=step,plan_sha256=p['identity_sha256'],resume_checkpoint=cp,checkpoints=checkpoints,
                    validation_points=points,initial_validation=initial_validation,cold_prefix16=prefix,
                    source_run_directories=history,resource_guard_checkpoints_used=extra_guard_count,
                    teacher_allocations=teacher_allocations+[dict(GPU_job=os.environ['SLURM_JOB_ID'],ledger=ledger.report(rt))],
                    new_retained_updates_this_allocation=step-first_retained,new_rollouts=0)
                write(out/'resource_yield.json',result);write(BASE/(arm+'_resource_yield.json'),result)
                write(BASE/(arm+'_status.json'),dict(status=result['status'],step=step,GPU_job=os.environ['SLURM_JOB_ID'],resume=str(out/'resource_yield.json')))
                print('RESOURCE_YIELD_NOT_COMPLETE',arm,step,flush=True)
                return
        assert data.coverage_report()['unique_episodes']==308
        assert data.coverage_report()['unique_windows']==p['planned_coverage']['windows']
        selected=select_checkpoint(checkpoints,points)
        rt.model.eval();current=val.get(0)['current'];before=rt.predict_action(current,81);teacher=rt.teacher;rt.teacher=None
        try:after=rt.predict_action(current,81)
        finally:rt.teacher=teacher
        assert np.array_equal(before,after)
        teacher_allocations.append(dict(GPU_job=os.environ['SLURM_JOB_ID'],ledger=ledger.report(rt)))
        result=dict(status='completed_action_key20000_GPU_pending_CPU',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],
            arm=arm,plan_sha256=p['identity_sha256'],updates=20000,qualification_prefix_updates=16,
            new_retained_updates_after_qualification=19984,cold_prefix16=prefix,
            common_initial_trainables_sha256=initial,coverage=data.coverage_report(),
            initial_validation=initial_validation,validation_points=points,checkpoints=checkpoints,
            selected_checkpoint=selected,selected_evaluation_step=selected['step'],
            selection='minimum full142clean validation actionFM among4milestones;earlierstep tie; noOOD',
            source_run_directories=history,resource_guard_checkpoints_used=extra_guard_count,
            teacher_removed_actions_exact=True,online_teacher=False,new_rollouts=0,
            teacher_cost=rt.teacher.cost() if rt.teacher is not None else None,
            validation_teacher_cost=rt.validation_teacher.cost() if hasattr(rt,'validation_teacher') else None,
            raw_teacher_cost_scope='Current allocation cumulative counters only; use teacher_accounting for separated full main-run costs',
            teacher_allocations=teacher_allocations,teacher_accounting=aggregate(teacher_allocations),
            original_qualification_teacher_cost=qr['teacher_cost'],
            elapsed_current_allocation_measurement_seconds=time.monotonic()-started,
            resources=resources,control_or_OOD_gain='unmeasured')
        plan();write(out/'completed.json',result)
        write(BASE/(arm+'_completed.json'),dict(status=result['status'],result=str(out/'completed.json'),sha256=sha(out/'completed.json')))
        write(BASE/(arm+'_status.json'),dict(status='GPU_completed_CPU_pending',GPU_job=os.environ['SLURM_JOB_ID'],step=20000))
        print('MATCHED_ACTION_KEY20000_COMPLETE',arm,flush=True)


if __name__=='__main__':
    try:main()
    except Exception:
        write(BASE/('failed_'+os.environ.get('SLURM_JOB_ID','unknown')+'.json'),
              dict(status='failed',error=traceback.format_exc(),new_rollouts=0,not_a_completed_model=True))
        raise
