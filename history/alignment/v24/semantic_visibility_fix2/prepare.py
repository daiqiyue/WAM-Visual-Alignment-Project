"""Fix only current declared semantic-site visibility; freeze qualification and impact audit."""
import datetime
from pathlib import Path
import shutil
from .common import HERE,ROOT,LEGACY,read,sha,digest,write_new


def main():
    from v24.visited_state_intervention1.common import gate as old_gate
    old=old_gate();assert read(LEGACY/'evidence/CPU_full_admission.json')['passed']
    review=read(LEGACY/'evidence/AI_full_video_review.json');assert review['actually_viewed_figures']==40
    assert read(HERE/'evidence/CPU_fixture_locked.json')['passed']
    names=['semantic_probe.py','cpu_fixture.py','common.py','prepare.py','replay.py','run.py','run.sbatch','admit.py','admit.sbatch','audit_admit.py','audit_admit.sbatch']
    native_base=ROOT/'alignment/v24/semantic_visibility_fix1/outputs/uniform_memory/task02/native_base'
    reference=read(native_base/'result.json');assert reference['state']=='completed_saved_command_semantic_replay' and reference['recorded_steps']==266
    files=[HERE/n for n in names]+[native_base/'result.json',native_base/'capture_arrays.npz',HERE/'evidence/CPU_fixture_locked.json',
        LEGACY/'evidence/AI_full_video_review.json',LEGACY/'evidence/semantic_visual_validity_notice.json',
        ROOT/'alignment/v24/replay_clean_qualification6/sensor_probe.py',ROOT/'alignment/v24/replay_clean_qualification6/full_data.py',
        ROOT/'alignment/v24/replay_clean_qualification6/worker.py',
        ROOT/'alignment/vendor/LIBERO-plus/libero/libero/envs/objects/articulated_objects.py',
        ROOT/'alignment/vendor/LIBERO-plus/libero/libero/envs/bddl_base_domain.py',
        ROOT/'alignment/vendor/LIBERO-plus/libero/libero/envs/problems/libero_kitchen_tabletop_manipulation.py']
    for case in old['cases']:
        folder=LEGACY/'outputs'/case['setting']/f'task{case["task_index"]:02d}'/'canonical_current'
        files += [folder/n for n in ['result.json','arrays.npz','branch_start.npz']]
    plan=dict(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),legacy_plan_sha256=old['identity_sha256'],
        state='planned_correction_qualification_and20_trajectory_impact_audit',cases=old['cases'],models=old['models'],native_base_reference_directory=str(native_base),
        change='Synchronize alpha only for LIBERO-declared semantic visual sites at native camera sample time; preserve static background, site RGB/geometry, source model/data/RNG. Restore canonical model after render.',
        qualification=[['uniform_memory',2,'probe'],['uniform_memory',0,'probe']],reused_completed_native_base_steps=266,
        audit='All20 old canonical action trajectories, four deterministic shards, reusing2 qualified probe replays.',
        all_old_results_preserved=True,policy_calls=0,new_policy_rollouts=0,training_updates=0,
        neural_rerun_selection='Only trajectories with actual corrected-vs-legacy camera pixels different at old policy replan times. Selection independent of task success.',
        sources={str(f.resolve()):sha(f) for f in files})
    plan['identity_sha256']=digest(plan);write_new(HERE/'evidence/plan.json',plan)
    archive=HERE/'evidence/source_snapshot';archive.mkdir()
    for n in names:shutil.copyfile(HERE/n,archive/n)
    print(dict(plan_sha256=plan['identity_sha256'],cases=len(plan['cases']),new_neural_rollouts=0))


if __name__=='__main__':main()
