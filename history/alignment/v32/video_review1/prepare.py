"""Lock unbiased video review before new policy outcomes; reuse old frame audit."""
import ast
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from .common import HERE, EV, ROOT, read, sha, digest, source_gate, completed


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['SLURM_JOB_ID']
    assert 'torch' not in sys.modules
    training,old,evaluation=source_gate()
    prior_plan=read(ROOT/'alignment/v30/evaluation/evidence/source_plan.json')
    assert prior_plan['cases_sha256']==evaluation['cases_sha256']
    prior=read(ROOT/'alignment/v30/video_review1/evidence/videos_summary.json')
    completed(prior['CPU_job'])
    assert len(prior['figures'])==40 and prior['requested_frame_cells']==960
    assert prior['no_case_outcome_selection'] and prior['new_GPU_jobs']==prior['new_rollouts']==0
    reviews=read(ROOT/'alignment/v30/video_review1/evidence/actual_AI_case_reviews.json')
    assert reviews['actual_unique_case_images']==40 and all(r['actually_AI_viewed'] for r in reviews['cases'])
    sources=dict(evaluation['sources'])
    files=list(HERE.glob('*.py'))+list(HERE.glob('*.sbatch'))
    files += [ROOT/'alignment/v30/video_review1/evidence/actual_AI_case_reviews.json',ROOT/'alignment/v30/video_review1/evidence/videos_summary.json',ROOT/'alignment/v30/video_review1/videos.py',
              ROOT/'alignment/v20/retry1/diagnostics/all_case_videos/extract.py',
              ROOT/'alignment/v30/evaluation/evidence/source_plan.json',
              ROOT/'alignment/v30/evaluation/evidence/by_case.csv',ROOT/'alignment/v30/evaluation/evidence/summary.json']
    for p in files:
        if p.suffix=='.py':ast.parse(p.read_text())
        if p.suffix=='.sbatch':subprocess.run(['bash','-n',str(p)],check=True)
        sources[str(p.relative_to(ROOT))]=sha(p)
    plan=dict(state='locked_all40_four_model_CPU_video_review_before_new_outcomes',
        CPU_preflight_job=os.environ['SLURM_JOB_ID'],created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        training_plan_sha256=training['identity_sha256'],evaluation_source_sha256=evaluation['identity_sha256'],
        case_ids=[r['case_id'] for r in old['evaluation_cases']],cases_sha256=evaluation['cases_sha256'],
        settings=['background_aug','uniform_memory','sampled_visual_gradient_route','expert_action_target'],
        fixed_preaction_steps=[0,64,128,192,256,384],requested_frame_cells=960,
        cameras='Unchanged external | wrist in each256x512 native recorded frame',
        original_frame_mapping_audit_reused_from=prior['CPU_job'],original_960_actual_cells_audited=True,
        select_cases='All40 regardless of success, paired gains/losses or action differences',
        requires='Actual strict v32 policy report plus v30 component comparison after locked5000 restore',
        missing_frames='Leave blank after actual termination; never synthesize missing frames',
        reuse_old_videos=120,new_videos_already_counted_in_control_report=40,
        new_policy_rollouts=0,new_model_forward=0,new_GPU_jobs=0,
        review_scope='Sparse AI image review separately recorded after actual viewing; no human or full video playback claim',
        formal_or_reserved=False,goal_achieved=False,sources=sources)
    plan['identity_sha256']=digest(plan)
    with (EV/'source_plan.json').open('x') as stream:json.dump(plan,stream,indent=2)
    proof=dict(passed=True,CPU_job=os.environ['SLURM_JOB_ID'],source_plan_sha256=plan['identity_sha256'],
        identical40_case_protocol=True,original_extractor_and_actual_frame_count_shape_audit_reused=True,
        no_outcome_case_selection=True,new_videos_generated=0,new_GPU_jobs=0,new_rollouts=0,Torch_imported=False)
    with (EV/'CPU_preflight.json').open('x') as stream:json.dump(proof,stream,indent=2)
    print(proof,flush=True)


if __name__=='__main__':main()
