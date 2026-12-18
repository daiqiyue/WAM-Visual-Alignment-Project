"""CPU checkpoint audit retaining all failed-attempt optimizer calls/costs."""
import json
import os
from pathlib import Path
import torch
from native_kv_weight_followup.state_digest import digest_state
from v34.verify_training import same_values
from .audit_qualification import inspect
from .study_common import BASE,ROOT,ARMS,checked,read,write,sha,done


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(2)
    pointer=read(BASE/'QUALIFICATION_COMPLETED.json');done(pointer['job'])
    assert sha(pointer['path'])==pointer['sha256'];proof=read(pointer['path'])
    assert proof['actual_optimizer_calls']==94 and proof['retained_policy_updates']==48
    assert proof['new_recovery_optimizer_calls']==41 and proof['new_recovery_retained_updates']==32
    assert proof['discarded_probe_updates']==46 and proof['failed_GPU_seconds']==1038
    assert sha(proof['recovery_contract'])==proof['recovery_contract_sha256']
    assert all(sha(ROOT/name)==value for name,value in proof['recovery_sources'].items())
    regression=read(proof['zero_regression'])
    assert regression['all_exact'] and len(regression['rows'])==17 and regression['actual_optimizer_calls']==34
    results={}
    for arm in ARMS:
        p=checked(arm);r=proof['results'][arm]
        assert r['arm']==arm and r['plan']==p['identity_sha256'] and r['retained_new_updates']==16
        assert r['actual_optimizer_calls']==(22 if arm=='mean_none' else 19)
        if arm=='mean_none':
            assert r['new_retained_updates_in_recovery']==0 and r['retained_updates_job']=='7295764'
            assert r['retained_update_seconds'] is None and len(r['recovery_discarded_probe_seconds'])==3
            actual=read(Path(pointer['path']).parent/'mean_none/minimal_actual_reproduction.json')
            assert actual['actual_training_trace']==list(range(8)) and actual['sampling_trace']==list(range(8))*4
            assert actual['old_assert_after_training_would_fail'] and actual['full_saved_state_restored']
        for key in ('hot_restore_next_update_exact','cold_restore_next_update_exact',
            'full_parameter_AdamW_RNG_restore_exact','weights_only_cold_inference_exact',
            'reference_removed_inference_exact','teacher_readout_not_in_policy','original784tokens_8readers_4sampling_steps'):
            assert r[key],key
        full=inspect(r['bundle']['recovery'],p,True);weights=inspect(r['bundle']['permanent'],p,False)
        assert same_values(full['parameters'],weights['parameters'])
        assert digest_state(dict(parameters=full['parameters'],optimizer=full['optimizer'],rng=full['rng']))==r['full_state_sha256']
        assert sha(r['updates_path'])==r['updates_sha256']
        rows=[json.loads(line) for line in Path(r['updates_path']).read_text().splitlines()]
        assert len(rows)==16 and [row['step'] for row in rows]==list(range(10001,10017))
        assert [row['key'] for row in rows]==[row['reference']['key'] for row in p['schedule'][:16]]
        assert {row['mode'] for row in rows}=={p['mode']} and {row['mean_weight'] for row in rows}=={p['mean_weight']}
        assert rows[0]==r['first_update'] and rows[-1]==r['last_update']
        assert r['initial_fingerprint']==p['initialization']['fingerprint']!=r['checkpoint_fingerprint']
        results[arm]=r;del full,weights
    assert 34+sum(r['actual_optimizer_calls'] for r in results.values())==94
    assert len({r['checkpoint_fingerprint'] for r in results.values()})==3
    job=os.environ['SLURM_JOB_ID'];out=BASE/('qualification_recovery_CPU_'+job);out.mkdir()
    audit=dict(status='completed_independent_CPU_trace_recovery_checkpoint_audit',CPU_job=job,GPU_job=pointer['job'],
        GPU_jobs=proof['GPU_jobs'],all_three_arms_passed=True,results=results,
        actual_optimizer_calls_including_failed=94,retained_policy_updates=48,
        full_optimizer_parameters_RNG_digest_verified=True,permanent_weights_equal_full_checkpoint=True,
        recovery_sources=proof['recovery_sources'],recovery_contract=proof['recovery_contract'],
        recovery_contract_sha256=proof['recovery_contract_sha256'],new_rollouts=0,long_training_admitted=False)
    write(out/'completed.json',audit)
    write(BASE/'QUALIFICATION_VERIFIED.json',dict(path=str(out/'completed.json'),sha256=sha(out/'completed.json'),job=job))
    print('REAL_TRACE_ORDER_RECOVERY_AND_THREE_ARM_QUALIFICATION_CPU_VERIFIED',flush=True)


if __name__=='__main__':main()
