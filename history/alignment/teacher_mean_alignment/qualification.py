"""Actual optimizer regression and three independent16-update cold recoveries.

This gate does not admit long training or generate closed-loop scores.
All probe updates are discarded; only16 updates per arm are retained.
"""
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
from native_kv_weight_followup.state_digest import digest_state
from native_kv_weight_followup.update import CurrentTeacher
from policy_reference_alignment import core as reference
from . import training_core
from .objective import FrozenMeanReadout
from .study_common import BASE,ARMS,checked,read,write,sha,save_bundle


def progress(value):
    # Scientific records are create-only. Only this declared live observer moves.
    path=BASE/'qualification_status.json'
    temporary=BASE/('qualification_status.'+os.environ['SLURM_JOB_ID']+'.tmp')
    with temporary.open('x') as stream:json.dump(value,stream,indent=2)
    temporary.replace(path)


def dispose(runtime):
    reference.dispose(runtime)


def zero_regression(out,p,targeter,teacher):
    expected=[]
    runtime,opt=reference.restore(out/'original_runtime',p)
    data=Windows('train')
    keys=('step','key','action','video','reference_loss','reference_weight','gradient_norm')
    for row in p['schedule'][:17]:
        record=reference.update(runtime,opt,data,row,0.,None,beta=1.)
        expected.append(dict(record={k:record[k] for k in keys},state=digest_state(reference.state(runtime,opt))))
        print('ORIGINAL_REFERENCE_UPDATE',record['step'],flush=True)
    dispose(runtime);del runtime,opt,data;gc.collect();torch.cuda.empty_cache()
    runtime,opt=reference.restore(out/'zero_mean_runtime',p)
    data=Windows('train');rows=[]
    for row,want in zip(p['schedule'][:17],expected):
        actual=training_core.update(runtime,opt,data,row,'teacher_mean',0.,targeter,teacher)
        assert {k:actual[k] for k in keys}==want['record'],(row['index'],'loss/gradient mismatch')
        state=digest_state(reference.state(runtime,opt))
        assert state==want['state'],(row['index'],'full parameter/AdamW/RNG mismatch')
        rows.append(dict(step=actual['step'],record=actual,full_state_sha256=state))
        write(out/f'zero_regression_step_{actual["step"]}.json',dict(completed=len(rows),expected=17))
        print('ZERO_MEAN_UPDATE_EXACT',actual['step'],flush=True)
    assert reference.reference_fingerprint(runtime)==p['initialization']['fingerprint']
    write(out/'zero_regression_verified.json',dict(all_exact=True,rows=rows,
        actual_optimizer_calls=34,retained_updates=0,teacher_target_computed_but_weight_zero=True))
    dispose(runtime);del runtime,opt,data;gc.collect();torch.cuda.empty_cache()


def qualify_arm(out,arm,p,targeter,teacher):
    log=out/arm;log.mkdir()
    runtime,opt=reference.restore(log/'runtime',p)
    initial=fingerprint(runtime.model);assert initial==p['initialization']['fingerprint']
    data=Windows('train');fixture=Windows('validation').get(0)['current']
    rows=[];seconds=[]
    with (log/'updates.jsonl').open('x',buffering=1) as stream:
        for row in p['schedule'][:16]:
            tick=perf_counter()
            record=training_core.update(runtime,opt,data,row,p['mode'],p['mean_weight'],targeter,teacher)
            torch.cuda.synchronize();seconds.append(perf_counter()-tick);rows.append(record)
            stream.write(json.dumps(record)+'\n')
            progress(dict(job=os.environ['SLURM_JOB_ID'],status='running',arm=arm,step=record['step']))
            print('MEAN_ACTUAL_UPDATE',arm,record['step'],record['action'],record['mean_loss'],flush=True)
    coverage=data.coverage_report();fp=fingerprint(runtime.model);assert fp!=initial
    bundle=save_bundle(arm,runtime,opt,10016,coverage,p,weights_snapshot=True)
    saved=reference.state(runtime,opt)
    action=runtime.predict_action(fixture,81)
    assert action.shape==(8,7) and np.isfinite(action).all()
    assert same_values(saved,reference.state(runtime,opt))
    fixed=runtime.fixed_reference;del runtime.fixed_reference
    np.testing.assert_array_equal(action,runtime.predict_action(fixture,81))
    runtime.fixed_reference=fixed;del fixed
    assert same_values(saved,reference.state(runtime,opt))
    first=training_core.update(runtime,opt,data,p['schedule'][16],p['mode'],p['mean_weight'],targeter,teacher)
    expected=reference.state(runtime,opt)
    load(bundle['recovery'],runtime,p,opt)
    second=training_core.update(runtime,opt,data,p['schedule'][16],p['mode'],p['mean_weight'],targeter,teacher)
    assert first==second and same_values(expected,reference.state(runtime,opt))
    dispose(runtime);del runtime,opt,data;gc.collect();torch.cuda.empty_cache()
    cold,cold_opt=reference.restore(log/'cold_runtime',p)
    # Start cold from C0, then load weights-only for actual inference equality.
    assert load(bundle['permanent'],cold,p)['step']==10016
    assert fingerprint(cold.model)==fp
    np.testing.assert_array_equal(action,cold.predict_action(fixture,81))
    assert load(bundle['recovery'],cold,p,cold_opt)['step']==10016
    assert same_values(saved,reference.state(cold,cold_opt))
    assert reference.reference_fingerprint(cold)==initial
    np.testing.assert_array_equal(action,cold.predict_action(fixture,81))
    third=training_core.update(cold,cold_opt,Windows('train'),p['schedule'][16],p['mode'],p['mean_weight'],targeter,teacher)
    assert first==third and same_values(expected,reference.state(cold,cold_opt))
    load(bundle['recovery'],cold,p,cold_opt)
    assert same_values(saved,reference.state(cold,cold_opt))
    assert cold.teacher is None and cold.model.action_model._memories is None
    assert cold.model.action_model.routing_trace==list(range(8))*4
    parameters=[v for v in cold.model.parameters() if v.requires_grad]
    assert len(parameters)==336 and sum(v.numel() for v in parameters)==8160256
    assert all(v.dtype==torch.float32 for v in parameters)
    assert all(not v.requires_grad and v.grad is None for v in targeter.buffers.values())
    result=dict(job=os.environ['SLURM_JOB_ID'],arm=arm,mode=p['mode'],plan=p['identity_sha256'],
        initial_fingerprint=initial,checkpoint_fingerprint=fp,step=10016,
        retained_new_updates=16,actual_optimizer_calls=19,discarded_probe_updates=3,
        bundle=bundle,coverage=coverage,full_state_sha256=digest_state(saved),
        hot_restore_next_update_exact=True,cold_restore_next_update_exact=True,
        full_parameter_AdamW_RNG_restore_exact=True,weights_only_cold_inference_exact=True,
        weights_only_exact_training_resume_available=False,reference_removed_inference_exact=True,
        physical_action_shape=[8,7],teacher_readout_not_in_policy=True,
        original784tokens_8readers_4sampling_steps=True,trainable_tensors=336,FP32_trainable_parameters=8160256,
        first_update=rows[0],last_update=rows[-1],retained_update_seconds=seconds,
        teacher_cost=teacher.cost() if teacher else None,
        updates_path=str(log/'updates.jsonl'),updates_sha256=sha(log/'updates.jsonl'),
        new_rollouts=0,long_training_admitted=False)
    write(log/'completed.json',result)
    dispose(cold);del cold,cold_opt,saved,expected,parameters;gc.collect();torch.cuda.empty_cache()
    return result


def main():
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    live_allocation();assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    plans={arm:checked(arm) for arm in ARMS};admitted=read(BASE/'qualification_admission.json')
    assert admitted['plans']=={arm:p['identity_sha256'] for arm,p in plans.items()}
    job=os.environ['SLURM_JOB_ID'];out=BASE/('qualification_GPU_'+job);out.mkdir()
    write(out/'plans_at_execution.json',plans)
    targeter=FrozenMeanReadout(plans[ARMS[0]]['readout'],'cuda');teacher=CurrentTeacher()
    progress(dict(job=job,status='running',phase='zero17_regression'))
    zero_regression(out,plans[ARMS[0]],targeter,teacher)
    results={}
    for arm,p in plans.items():
        active_teacher=teacher if p['mode']=='teacher_mean' else None
        results[arm]=qualify_arm(out,arm,p,targeter,active_teacher)
    assert all(not v.requires_grad and v.grad is None for v in teacher.original.model.parameters())
    write(out/'completed.json',dict(job=job,status='completed_actual_optimizer_qualification',results=results,
        zero_regression=str(out/'zero_regression_verified.json'),actual_optimizer_calls=91,
        retained_policy_updates=48,discarded_probe_updates=43,new_rollouts=0,long_training_admitted=False))
    write(BASE/'QUALIFICATION_COMPLETED.json',dict(job=job,path=str(out/'completed.json'),sha256=sha(out/'completed.json')))
    progress(dict(job=job,status='completed_GPU_independent_CPU_audit_pending',new_rollouts=0,long_training_admitted=False))
    print('THREE_ARM_MEAN_OPTIMIZER_COLD_RECOVERY_COMPLETED',flush=True)


if __name__=='__main__':main()
