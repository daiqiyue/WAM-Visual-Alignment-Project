"""Recover a misplaced trace assertion; do not retrain the saved none prefix.

Original qualification source stays immutable. The only copied-function change
checks training routing after training, and sampling routing after sampling.
"""
import argparse
import gc
import inspect
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch

from v6.data import Windows
from v34.verify_training import same_values
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import decompress,stream_sha,load
from native_kv_weight_followup.update import CurrentTeacher
from policy_reference_alignment import core as reference
from . import qualification as original
from . import training_core
from .objective import FrozenMeanReadout
from .study_common import BASE,ROOT,ASSETS,ARMS,checked,read,write,sha,digest

HERE=BASE/'trace_recovery_7295764'


def patched_source():
    source=inspect.getsource(original.qualify_arm)
    old='    assert cold.model.action_model.routing_trace==list(range(8))*4\n'
    assert source.count(old)==1
    new=('    assert cold.model.action_model.routing_trace==list(range(8))\n'
         '    np.testing.assert_array_equal(action,cold.predict_action(fixture,81))\n'
         '    assert same_values(saved,reference.state(cold,cold_opt))\n'+old)
    return source.replace(old,new)


def receipt(path,p,complete):
    with path.open('rb') as stream:raw=decompress(stream)
    answer=dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path),
        format='gzip_of_original_torch_serialization',uncompressed_bytes=raw.getbuffer().nbytes,
        uncompressed_sha256=stream_sha(raw),exact_training_resume_available=complete,
        tensor_or_optimizer_precision_changed=False)
    state=torch.load(raw,map_location='cpu',weights_only=False)
    assert state['plan_sha256']==p['identity_sha256'] and state['sources']==p['sources'] and state['step']==10016
    assert state['exact_training_resume_available']==complete and (state['optimizer'] is not None)==complete
    assert len(state['parameters'])==336 and sum(t.numel() for t in state['parameters'].values())==8160256
    return answer,state


def prepare():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not torch.cuda.is_available()
    torch.set_num_threads(2);HERE.mkdir()
    raw=subprocess.check_output(['sacct','-X','-n','-P','-j','7295764','-o','JobIDRaw,State,ExitCode,ElapsedRaw'],text=True)
    assert '7295764|FAILED|1:0|1038' in raw
    failure=BASE/'qualify-7295764.log';text=failure.read_text()
    assert 'assert cold.model.action_model.routing_trace==list(range(8))*4' in text and 'AssertionError' in text
    old=BASE/'qualification_GPU_7295764';regression=read(old/'zero_regression_verified.json')
    assert regression['all_exact'] and len(regression['rows'])==17 and regression['actual_optimizer_calls']==34
    p=checked('mean_none');folder=ASSETS/'training/mean_none'
    full,state=receipt(folder/'recovery_latest.pt.gz',p,True)
    weights,only=receipt(folder/'checkpoint_10016_weights.pt.gz',p,False)
    assert same_values(state['parameters'],only['parameters']) and state['coverage']['unique_windows']==16
    before=reference.digest_state(dict(parameters=state['parameters'],optimizer=state['optimizer'],rng=state['rng']))
    assert not (ASSETS/'training/mean_task').exists() and not (ASSETS/'training/mean_teacher').exists()
    sources=[Path(__file__),BASE/'RECOVER_GPU.sbatch',BASE/'RECOVER_CPU.sbatch',BASE/'audit_trace_recovery.py',
        BASE/'qualification.py',BASE/'audit_qualification.py',failure,old/'zero_regression_verified.json',old/'mean_none/updates.jsonl']
    (HERE/'corrected_qualify_arm_at_lock.py').write_text(patched_source())
    sources.append(HERE/'corrected_qualify_arm_at_lock.py')
    plan=dict(original_failed_GPU='7295764',original_GPU_seconds=1038,
        original_failed_optimizer_calls=53,original_retained_mean_none_updates=16,
        original_discarded_none_probes=3,original_zero_regression_calls=34,
        original_qualification_plans={a:checked(a)['identity_sha256'] for a in ARMS},
        old_zero_regression=str(old/'zero_regression_verified.json'),old_none_updates=str(old/'mean_none/updates.jsonl'),
        none_bundle=dict(recovery=full,permanent=weights),none_state_sha256=before,
        planned_recovery_optimizer_calls=41,planned_total_optimizer_calls_including_failed=94,
        planned_total_retained_updates=48,
        fix='Move sampling-trace assertion after actual sampling; verify preceding training trace is8. No model/loss/RNG/optimizer change. Reuse none16 and zero17.',
        sources={str(f.relative_to(ROOT)):sha(f) for f in sources})
    plan['identity_sha256']=digest(plan);write(HERE/'contract.json',plan)
    write(HERE/'CPU_saved_prefix_verified.json',dict(full_state_sha256=before,
        full_and_weights_FP32_equal=True,checkpoint_files_unchanged=True,
        none16_updates_reused_not_retrained=True,zero17_regression_reused_not_recomputed=True,new_policy_updates=0))
    print('FAILED_TRACE_CHECK_RECOVERY_LOCKED',plan['identity_sha256'],flush=True)


def recover_none(out,p,contract,targeter):
    log=out/'mean_none';log.mkdir();bundle=contract['none_bundle']
    runtime,opt=reference.restore(log/'cold_runtime',p)
    fixture=Windows('validation').get(0)['current'];data=Windows('train')
    assert load(bundle['permanent'],runtime,p)['step']==10016
    fp=fingerprint(runtime.model);assert fp!=p['initialization']['fingerprint']
    action=runtime.predict_action(fixture,81)
    assert runtime.model.action_model.routing_trace==list(range(8))*4
    payload=load(bundle['recovery'],runtime,p,opt);saved=reference.state(runtime,opt)
    assert reference.digest_state(saved)==contract['none_state_sha256']
    np.testing.assert_array_equal(action,runtime.predict_action(fixture,81))
    ticks=[]
    def update(r,o,d):
        tick=perf_counter();record=training_core.update(r,o,d,p['schedule'][16],'none',0.,targeter,None)
        torch.cuda.synchronize();ticks.append(perf_counter()-tick);return record
    first=update(runtime,opt,data);expected=reference.state(runtime,opt)
    training_trace=list(runtime.model.action_model.routing_trace)
    assert training_trace==list(range(8))
    load(bundle['recovery'],runtime,p,opt)
    assert list(runtime.model.action_model.routing_trace)==training_trace
    write(log/'minimal_actual_reproduction.json',dict(
        sampling_trace=list(range(8))*4,actual_training_trace=training_trace,
        checkpoint_load_does_not_run_sampling=True,old_assert_after_training_would_fail=True,
        full_saved_state_restored=reference.digest_state(reference.state(runtime,opt))==contract['none_state_sha256'],
        policy_or_action_protocol_changed=False))
    second=update(runtime,opt,data)
    assert first==second and same_values(expected,reference.state(runtime,opt))
    reference.dispose(runtime);del runtime,opt,data;gc.collect();torch.cuda.empty_cache()
    cold,cold_opt=reference.restore(log/'second_cold_runtime',p)
    load(bundle['recovery'],cold,p,cold_opt)
    assert same_values(saved,reference.state(cold,cold_opt))
    np.testing.assert_array_equal(action,cold.predict_action(fixture,81))
    third=update(cold,cold_opt,Windows('train'))
    assert first==third and same_values(expected,reference.state(cold,cold_opt))
    load(bundle['recovery'],cold,p,cold_opt)
    fixed=cold.fixed_reference;del cold.fixed_reference
    np.testing.assert_array_equal(action,cold.predict_action(fixture,81))
    cold.fixed_reference=fixed;del fixed
    assert same_values(saved,reference.state(cold,cold_opt)) and cold.model.action_model.routing_trace==list(range(8))*4
    assert reference.reference_fingerprint(cold)==p['initialization']['fingerprint']
    rows=[json.loads(line) for line in Path(contract['old_none_updates']).read_text().splitlines()]
    result=dict(job=os.environ['SLURM_JOB_ID'],retained_updates_job='7295764',arm='mean_none',mode='none',
        plan=p['identity_sha256'],initial_fingerprint=p['initialization']['fingerprint'],checkpoint_fingerprint=fp,
        step=10016,retained_new_updates=16,actual_optimizer_calls=22,discarded_probe_updates=6,
        new_retained_updates_in_recovery=0,new_optimizer_calls_in_recovery=3,
        bundle=bundle,coverage=payload['coverage'],full_state_sha256=contract['none_state_sha256'],
        hot_restore_next_update_exact=True,cold_restore_next_update_exact=True,
        full_parameter_AdamW_RNG_restore_exact=True,weights_only_cold_inference_exact=True,
        weights_only_exact_training_resume_available=False,reference_removed_inference_exact=True,
        physical_action_shape=[8,7],teacher_readout_not_in_policy=True,original784tokens_8readers_4sampling_steps=True,
        trainable_tensors=336,FP32_trainable_parameters=8160256,first_update=rows[0],last_update=rows[-1],
        retained_update_seconds=None,retained_timing_unavailable='Original failed before timing list was committed; not reconstructed from counts.',
        recovery_discarded_probe_seconds=ticks,teacher_cost=None,updates_path=contract['old_none_updates'],
        updates_sha256=sha(contract['old_none_updates']),new_rollouts=0,long_training_admitted=False)
    write(log/'completed.json',result)
    reference.dispose(cold);del cold,cold_opt,saved,expected;gc.collect();torch.cuda.empty_cache()
    return result


def run():
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    live_allocation();assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    contract=read(HERE/'contract.json')
    assert contract['identity_sha256']==digest({k:v for k,v in contract.items() if k!='identity_sha256'})
    assert all(sha(ROOT/name)==value for name,value in contract['sources'].items())
    plans={a:checked(a) for a in ARMS}
    assert {a:p['identity_sha256'] for a,p in plans.items()}==contract['original_qualification_plans']
    job=os.environ['SLURM_JOB_ID'];out=BASE/('qualification_recovery_GPU_'+job);out.mkdir()
    write(out/'contract_at_execution.json',contract)
    targeter=FrozenMeanReadout(plans['mean_none']['readout'],'cuda');teacher=CurrentTeacher()
    results={'mean_none':recover_none(out,plans['mean_none'],contract,targeter)}
    source=patched_source();assert source==(HERE/'corrected_qualify_arm_at_lock.py').read_text()
    namespace=vars(original).copy();exec(compile(source,str(HERE/'corrected_qualify_arm_at_lock.py'),'exec'),namespace)
    corrected=namespace['qualify_arm']
    for arm in ('mean_task','mean_teacher'):
        results[arm]=corrected(out,arm,plans[arm],targeter,teacher if arm=='mean_teacher' else None)
    proof=dict(job=job,GPU_jobs=['7295764',job],status='completed_actual_optimizer_qualification_with_trace_recovery',
        results=results,zero_regression=contract['old_zero_regression'],actual_optimizer_calls=94,
        retained_policy_updates=48,discarded_probe_updates=46,
        new_recovery_optimizer_calls=41,new_recovery_retained_updates=32,
        failed_GPU_seconds=1038,recovery_contract=str(HERE/'contract.json'),recovery_contract_sha256=sha(HERE/'contract.json'),
        recovery_sources=contract['sources'],new_rollouts=0,long_training_admitted=False)
    write(out/'completed.json',proof)
    write(BASE/'QUALIFICATION_COMPLETED.json',dict(job=job,path=str(out/'completed.json'),sha256=sha(out/'completed.json')))
    original.progress(dict(job=job,status='completed_GPU_recovery_independent_CPU_audit_pending',new_rollouts=0,long_training_admitted=False))
    print('THREE_ARM_TRACE_ORDER_RECOVERY_ACTUALLY_COMPLETED',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('prepare','run'))
    {'prepare':prepare,'run':run}[parser.parse_args().stage]()
