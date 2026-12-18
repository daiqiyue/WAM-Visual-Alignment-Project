"""Read actual three-arm GPU checkpoints on CPU; never run an optimizer."""
import gzip
import json
import os
from pathlib import Path

import torch
from native_kv_weight_followup.state_digest import digest_state
from v34.verify_training import same_values
from .study_common import BASE,ARMS,checked,read,write,sha,done


def inspect(receipt,p,complete):
    path=Path(receipt['path'])
    assert path.stat().st_size==receipt['bytes'] and sha(path)==receipt['sha256']
    with gzip.open(path,'rb') as stream:state=torch.load(stream,map_location='cpu',weights_only=False)
    assert state['plan_sha256']==p['identity_sha256'] and state['sources']==p['sources']
    assert state['step']==10016 and state['coverage']['unique_windows']==16
    assert state['exact_training_resume_available']==complete
    params=state['parameters']
    assert len(params)==336 and sum(t.numel() for t in params.values())==8160256
    assert all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in params.values())
    if complete:
        assert len(state['optimizer']['state'])==336
        for value in state['optimizer']['state'].values():
            assert all(value[k].dtype==torch.float32 and torch.isfinite(value[k]).all() for k in ('exp_avg','exp_avg_sq'))
    else:assert state['optimizer'] is None
    return state


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    pointer=read(BASE/'QUALIFICATION_COMPLETED.json');done(pointer['job'])
    assert sha(pointer['path'])==pointer['sha256'];result=read(pointer['path'])
    assert result['actual_optimizer_calls']==91 and result['retained_policy_updates']==48
    regression=read(result['zero_regression'])
    assert regression['all_exact'] and len(regression['rows'])==17 and regression['actual_optimizer_calls']==34
    assert regression['retained_updates']==0 and len({r['full_state_sha256'] for r in regression['rows']})==17
    results={}
    for arm in ARMS:
        p=checked(arm);record=result['results'][arm]
        assert record['arm']==arm and record['plan']==p['identity_sha256']
        assert record['retained_new_updates']==16 and record['actual_optimizer_calls']==19
        for key in ('hot_restore_next_update_exact','cold_restore_next_update_exact',
            'full_parameter_AdamW_RNG_restore_exact','weights_only_cold_inference_exact',
            'reference_removed_inference_exact','teacher_readout_not_in_policy','original784tokens_8readers_4sampling_steps'):
            assert record[key],key
        assert record['initial_fingerprint']==p['initialization']['fingerprint']
        assert record['checkpoint_fingerprint']!=record['initial_fingerprint']
        full=inspect(record['bundle']['recovery'],p,True)
        weights=inspect(record['bundle']['permanent'],p,False)
        assert same_values(full['parameters'],weights['parameters'])
        assert digest_state(dict(parameters=full['parameters'],optimizer=full['optimizer'],rng=full['rng']))==record['full_state_sha256']
        assert sha(record['updates_path'])==record['updates_sha256']
        rows=[json.loads(line) for line in Path(record['updates_path']).read_text().splitlines()]
        assert len(rows)==16 and [r['step'] for r in rows]==list(range(10001,10017))
        assert [r['key'] for r in rows]==[r['reference']['key'] for r in p['schedule'][:16]]
        assert rows[0]==record['first_update'] and rows[-1]==record['last_update']
        assert {r['mode'] for r in rows}=={p['mode']} and {r['mean_weight'] for r in rows}=={p['mean_weight']}
        assert all(r['reference_weight']==1. for r in rows)
        results[arm]=record
        del full,weights
    assert len({r['checkpoint_fingerprint'] for r in results.values()})==3
    job=os.environ['SLURM_JOB_ID'];out=BASE/('qualification_CPU_'+job);out.mkdir()
    audit=dict(status='completed_independent_CPU_checkpoint_audit',CPU_job=job,GPU_job=pointer['job'],
        all_three_arms_passed=True,results=results,regression_sha256=sha(result['zero_regression']),
        full_optimizer_parameters_RNG_digest_verified=True,permanent_weights_equal_full_checkpoint=True,
        new_rollouts=0,long_training_admitted=False)
    write(out/'completed.json',audit)
    write(BASE/'QUALIFICATION_VERIFIED.json',dict(path=str(out/'completed.json'),sha256=sha(out/'completed.json'),job=job))
    print('ACTUAL_THREE_ARM_QUALIFICATION_CPU_VERIFIED',flush=True)


if __name__=='__main__':main()
