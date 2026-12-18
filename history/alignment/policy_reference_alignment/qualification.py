"""Actual original-update regression, gradient proof, and paired cold recovery."""
import gc
import json
import os
from time import perf_counter
import numpy as np
import torch
from v6.data import Windows
from v34.verify_training import same_values
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load
from native_kv_weight_followup.update import update as native_update
from native_kv_weight_followup.state_digest import digest_state
from . import core
from .common import BASE, ASSETS, ARMS, ROOT, checked, done, read, write, sha, snapshot, save_checked


def release(runtime):
    core.dispose(runtime)


def zero_regression(out,p):
    expected=[]
    runtime,opt=core.restore(out/'original_runtime',p)
    ds=Windows('train')
    for row in p['schedule'][:17]:
        record=native_update(runtime,opt,ds,row,0.,None)
        expected.append(dict(record=record,state=digest_state(core.state(runtime,opt))))
        print('ZERO_REGRESSION_ORIGINAL',record['step'],flush=True)
    release(runtime);del runtime,opt,ds;gc.collect();torch.cuda.empty_cache()
    runtime,opt=core.restore(out/'zero_reference_runtime',p)
    ds=Windows('train');rows=[]
    for row,want in zip(p['schedule'][:17],expected):
        record=core.update(runtime,opt,ds,row,0.,None,beta=0.)
        keys=('step','key','action','video','auxiliary','gradient_norm','weight','gradient')
        assert {k:record[k] for k in keys}==want['record'], (row['index'],'loss or gradient mismatch')
        actual=digest_state(core.state(runtime,opt))
        assert actual==want['state'], (row['index'],'parameters/AdamW/RNG mismatch')
        rows.append(dict(step=record['step'],native_record=want['record'],full_state_sha256=actual,
                         reference_forward_executed=True,reference_loss=record['reference_loss']))
        write(out/'zero_regression_progress.json',dict(completed=len(rows),expected=17))
        print('ZERO_REGRESSION_EXACT',record['step'],flush=True)
    assert core.reference_fingerprint(runtime)==p['initialization']['fingerprint']
    write(out/'zero_regression_verified.json',dict(updates=17,all_exact=True,rows=rows,
          actual_optimizer_calls=34,retained_new_policy_updates=0,new_shared_checkpoints=0))
    release(runtime);del runtime,opt,ds;gc.collect();torch.cuda.empty_cache()


def gradient_proof(out,p):
    runtime,opt=core.restore(out/'gradient_runtime',p)
    point=p['anchor_gradient_probe_checkpoint']
    load(point['checkpoint'],runtime,read(point['checkpoint_plan']),opt)
    assert fingerprint(runtime.model)==point['fingerprint']
    ds=Windows('train');rows=[]
    for row in p['schedule'][:10]:
        item=ds.at(row['window'])
        before=digest_state(core.state(runtime,opt))
        evidence=core.anchor_gradient_probe(runtime,item,row['index'])
        assert digest_state(core.state(runtime,opt))==before
        assert core.reference_fingerprint(runtime)==p['initialization']['fingerprint']
        rows.append(dict(index=row['index'],key=item['key'],**evidence))
    write(out/'gradient_verified.json',dict(status='completed',fixed_first10_training_windows=True,
          drifted_checkpoint=point,rows=rows,optimizer_updates=0,source_is_not_new_training_initialization=True))
    release(runtime);del runtime,opt,ds;gc.collect();torch.cuda.empty_cache()


def qualify():
    admitted=read(BASE/'admission.json');done(admitted['cpu_job'])
    plans={arm:checked(arm) for arm in ARMS}
    assert admitted['plans']=={arm:p['identity_sha256'] for arm,p in plans.items()}
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    assert 'H100' in torch.cuda.get_device_name().upper()
    job=os.environ['SLURM_JOB_ID'];out=BASE/'qualification'/('GPU_'+job);out.mkdir(parents=True)
    snapshot(out,plans[ARMS[0]])
    write(BASE/'qualification_status.json',dict(job=job,status='running',phase='zero_weight17_regression'))
    zero_regression(out,plans[ARMS[0]])
    write(BASE/'qualification_status.json',dict(job=job,status='running',phase='gradient_proof_fixed10_train_windows'))
    gradient_proof(out,plans[ARMS[0]])
    results={}
    for arm,p in plans.items():
        log=out/arm;log.mkdir()
        runtime,opt=core.restore(log/'runtime',p)
        initial=fingerprint(runtime.model)
        teacher=core.CurrentTeacher() if p['alignment_weight'] else None
        ds=Windows('train');times=[];records=[]
        current=Windows('validation').get(0)['current']
        before=runtime.predict_action(current,81)
        assert before.shape==(8,7) and np.isfinite(before).all()
        with (log/'updates.jsonl').open('x',buffering=1) as stream:
            for ordinal,row in enumerate(p['schedule'][:16]):
                tick=perf_counter()
                rec=core.update(runtime,opt,ds,row,p['alignment_weight'],teacher,diagnostic=ordinal==0)
                torch.cuda.synchronize();times.append(perf_counter()-tick);records.append(rec)
                stream.write(json.dumps(rec)+'\n')
                write(BASE/'qualification_status.json',dict(job=job,status='running',phase='paired16',arm=arm,step=rec['step']))
                print('PAIRED_REFERENCE_UPDATE',arm,rec['step'],rec['action'],rec['reference_loss'],flush=True)
        assert initial==p['initialization']['fingerprint'] and fingerprint(runtime.model)!=initial
        coverage=ds.coverage_report()
        receipt=save_checked(ASSETS/'qualification'/arm/'checkpoint_10016.pt.gz',runtime,opt,10016,coverage,p)
        saved=core.state(runtime,opt);fp=fingerprint(runtime.model)
        first=core.update(runtime,opt,ds,p['schedule'][16],p['alignment_weight'],teacher)
        expected=core.state(runtime,opt)
        load(receipt,runtime,p,opt)
        second=core.update(runtime,opt,ds,p['schedule'][16],p['alignment_weight'],teacher)
        assert first==second and same_values(expected,core.state(runtime,opt))
        load(receipt,runtime,p,opt)
        action=runtime.predict_action(current,81)
        reference=runtime.fixed_reference;del runtime.fixed_reference
        np.testing.assert_array_equal(action,runtime.predict_action(current,81))
        runtime.fixed_reference=reference;del reference
        assert same_values(saved,core.state(runtime,opt))
        assert runtime.model.action_model.routing_trace==list(range(8))*4
        release(runtime);del runtime,opt;gc.collect();torch.cuda.empty_cache()
        cold,cold_opt=core.restore(log/'cold_runtime',p)
        assert load(receipt,cold,p,cold_opt)['step']==10016
        assert same_values(saved,core.state(cold,cold_opt))
        assert core.reference_fingerprint(cold)==initial
        np.testing.assert_array_equal(action,cold.predict_action(current,81))
        third=core.update(cold,cold_opt,Windows('train'),p['schedule'][16],p['alignment_weight'],teacher)
        assert first==third and same_values(expected,core.state(cold,cold_opt))
        load(receipt,cold,p,cold_opt)
        score=core.validation(cold,teacher,p,p['qualification_validation_indices'])
        assert same_values(saved,core.state(cold,cold_opt))
        assert core.reference_fingerprint(cold)==initial
        write(log/'validation_10016.json',score)
        result=dict(job=job,arm=arm,plan=p['identity_sha256'],initial_fingerprint=initial,
          retained_new_updates=16,actual_update_calls=19,step=10016,checkpoint=receipt,
          checkpoint_fingerprint=fp,coverage=coverage,full_state_sha256=digest_state(saved),
          optimizer_rng_parameters_next_update_exact=True,cold_restore_and_next_update_exact=True,
          physical_action_cold_restore_exact=True,reference_removed_inference_exact=True,
          fixed_reference_fingerprint=core.reference_fingerprint(cold),reference_not_registered_in_model=True,
          original_8_readers_4_sampling_steps=True,teacher_not_in_policy=True,
          first_update=records[0],last_update=records[-1],retained_update_seconds=times,
          teacher_cost=teacher.cost() if teacher else None,validation=score,
          updates_path=str(log/'updates.jsonl'),updates_sha256=sha(log/'updates.jsonl'))
        write(log/'completed.json',result);results[arm]=result
        release(cold);del cold,cold_opt,teacher,ds,saved,expected;gc.collect();torch.cuda.empty_cache()
    write(out/'completed.json',dict(job=job,status='completed',results=results,
          zero_regression=str(out/'zero_regression_verified.json'),gradient_proof=str(out/'gradient_verified.json'),
          same_common_initialization=True,new_rollouts=0))
    write(BASE/'qualification_gpu_completed.json',dict(path=str(out/'completed.json'),sha256=sha(out/'completed.json'),job=job))
    write(BASE/'qualification_status.json',dict(job=job,status='gpu_completed_cpu_audit_pending',new_rollouts=0))
