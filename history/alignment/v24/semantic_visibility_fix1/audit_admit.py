"""Classify all20 canonical trajectories by actual pixel impact, never success."""
import os
from .common import HERE,LEGACY,gate,read,sha,write_new


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan=gate();submission=read(HERE/'evidence/audit_submission.json')
    from v21.training_common import completed
    for job in submission['GPU_jobs']:completed(job)
    affected=[];unchanged=[];replays=0;command_steps=0
    for case in plan['cases']:
        folder=HERE/'outputs'/case['setting']/f'task{case["task_index"]:02d}'/'probe';p=read(folder/'result.json')
        assert p['state']=='completed_saved_command_semantic_replay' and p['plan_sha256']==plan['identity_sha256']
        assert p['all_legacy_physical_states_exact'] and p['legacy_initial_branch_RGB_exact']
        assert p['original_recorded_termination_exact'] and p['physical_model_checks']==78
        assert p['canonical_corrected_alpha_restored_and_source_unchanged']
        assert sha(p['arrays'])==p['arrays_sha256']
        detail=read(folder/'semantic_checks.json');rows=[r for r in detail if r['preaction']>=128]
        assert len(rows)==p['total_policy_camera_samples']
        changed=any(not r['legacy_and_corrected_pixels_equal'] for r in rows)
        assert changed==p['actual_policy_input_pixel_changed']
        row=dict(setting=case['setting'],task_index=case['task_index'],case_id=case['case_id'],
                 semantic_sites=p['semantic_site_links'],changed_policy_camera_samples=p['changed_policy_camera_samples'],
                 proof=str((folder/'result.json').resolve()),proof_sha256=sha(folder/'result.json'),
                 legacy_result=str((LEGACY/'outputs'/case['setting']/f'task{case["task_index"]:02d}'/'canonical_current/result.json').resolve()))
        (affected if changed else unchanged).append(row);replays+=1;command_steps+=p['recorded_steps']
    value=dict(passed=True,state='completed_all20_semantic_input_impact_audit',CPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'],affected=affected,unchanged=unchanged,
        selection='All20 old canonical trajectories replayed; rerun if any corrected policy-input pixel differs at original replan instants>=128. Never selected by success.',
        original_probe_replays=replays,replayed_command_steps=command_steps,policy_calls=0,new_policy_rollouts=0,training_updates=0,
        reuse_basis='For unchanged rows the correction returns the exact legacy sensor object without another render when alpha is equal; all policy replan RGB reconstructed under legacy/corrected paths are identical, branch128 legacy raw input and all saved physical states reproduced. Old actor/checkpoint/counter/RNG contract unchanged.',
        limitation='Old per-chunk raw RGB hashes beyond128 were not stored. Unchanged-row reuse relies on code-path equivalence and complete physical replay plus same-time image equality, not direct comparison to missing historical raw pixels. Old physical/source state changes are not new neural decisions.')
    write_new(HERE/'evidence/audit_admission.json',value);print({k:v for k,v in value.items() if k not in ['affected','unchanged']});print(dict(affected=[(r['setting'],r['task_index']) for r in affected],unchanged=len(unchanged)))


if __name__=='__main__':main()
