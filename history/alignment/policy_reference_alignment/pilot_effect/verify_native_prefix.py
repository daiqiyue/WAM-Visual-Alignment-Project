"""Check the reused native16 full state against this round's original update.

Rules out a cross-allocation/native-prefix mismatch when interpreting the
early parameter readback. Preserves its already completed raw results.
"""
import os
from pathlib import Path
from policy_reference_alignment.common import BASE,ROOT,read,write,sha,done


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    from native_kv_alignment_followup.checkpoint_effect import load
    from native_kv_weight_followup.state_digest import digest_state
    here=Path(__file__).resolve().parent
    plan=read(here/'plan.json');latest=read(here/'LATEST.json');done(latest['CPU_job'])
    assert sha(latest['summary'])==latest['sha256']
    pointer=read(BASE/'qualification_gpu_completed.json');done(pointer['job'])
    assert sha(pointer['path'])==pointer['sha256']
    q=read(pointer['path']);regression=read(q['zero_regression'])
    assert regression['updates']==17 and regression['all_exact']
    row=regression['rows'][15];assert row['step']==10016
    native=load(plan['points']['native16']['receipt'])
    actual=digest_state(dict(parameters=native['parameters'],optimizer=native['optimizer'],rng=native['rng']))
    exact=actual==row['full_state_sha256']
    destination=here/('native_prefix_CPU_'+os.environ['SLURM_JOB_ID']+'.json')
    assert not destination.exists()
    write(destination,dict(status='completed',CPU_job=os.environ['SLURM_JOB_ID'],
        old_native16_full_state_sha256=actual,this_round_original16_full_state_sha256=row['full_state_sha256'],
        exact_parameters_AdamW_RNG_across_original_native_allocations=exact,
        checkpoint=plan['points']['native16']['receipt'],regression_source=q['zero_regression'],
        regression_sha256=sha(q['zero_regression']),readback_sha256=latest['sha256'],
        script_sha256=sha(__file__),GPU_calls=0,optimizer_updates=0,new_rollouts=0,Shared_writes=0,
        interpretation='Exact identity supports using the oldnative16 comparator for FP32 parameter trajectories; it does not establish BF16 features/actions/control benefit.' if exact else
        'Full-state mismatch: do not attribute oldnative16/new differences solely to the anchor. Keep raw readback and both original states; diagnose differing state components before interpreting.'))
    print('OLD_NATIVE16_AND_CURRENT_ORIGINAL16_FULL_STATE_EXACT',exact,flush=True)


if __name__=='__main__':main()
