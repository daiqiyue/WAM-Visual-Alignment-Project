"""CPU lock all40 and decode existing four-category videos before new control results."""
import ast
import datetime
import json
import os
from pathlib import Path
import subprocess
from .common import HERE,BASE,ROOT,read,sha,digest,source_gate


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    assert not (HERE/'plan.json').exists()
    training,old,evaluation=source_gate();sources=dict(evaluation['sources'])
    validation=read(BASE/'validation71/offline_plan.json')
    for name,expected in validation['sources'].items():
        assert name not in sources or sources[name]==expected,name
        sources[name]=expected
    paths=list(HERE.glob('*.py'))+list(HERE.glob('*.sbatch'))
    paths+=[BASE/'evaluation/source_plan.json',BASE/'validation71/offline_plan.json',
            ROOT/'alignment/v20/retry1/diagnostics/all_case_videos/extract.py']
    for path in paths:
        if path.suffix=='.py':ast.parse(path.read_text(),filename=str(path))
        if path.suffix=='.sbatch':subprocess.run(['bash','-n',str(path)],check=True)
        sources[str(path.relative_to(ROOT))]=sha(path)
    plan=dict(state='locked_all40_three_model_CPU_analysis_before_new_v22_control',
        created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),training_plan_sha256=training['identity_sha256'],
        evaluation_source_sha256=evaluation['identity_sha256'],validation142_plan_sha256=validation['identity_sha256'],
        cases=old['evaluation_cases'],
        models=[dict(setting=s,label=l) for s,l in zip(['background_aug','uniform_memory','weighted_memory'],
            ['BG aug','Uniform Mem','Weighted Mem'])],fixed_steps=[0,128,256,384],
        last_frame='Last stored pre-action frame; not guaranteed terminal. Missing post-termination slots stay blank.',
        selection='All40 cases, all3 fixed5000 settings; independent of success or observed action changes',
        plots='Strict-report success rates and all120 individual case outcomes; no new scoring/selection',
        validation='Plot every predeclared142 metric against both read-only admitted controls; no control-success claim',
        scope='CPU reads completed artifacts only; no teacher, policy, renderer, training or new rollout',
        no_automatic_new_experiment=True,formal_or_reserved=False,goal_achieved=False,sources=sources)
    plan['identity_sha256']=digest(plan)
    with (HERE/'plan.json').open('x') as f:f.write(json.dumps(plan,indent=2)+'\n')
    from v20.retry1.diagnostics.all_case_videos.extract import video_frames
    import csv
    records=list(csv.DictReader((ROOT/'alignment/v21/evaluation/by_case.csv').open()))
    records={r['case_id']:r for r in records if r['setting']=='new_aug'}
    seen=set();decoded=[]
    for case in plan['cases']:
        if case['category'] in seen:continue
        seen.add(case['category']);row=records[case['case_id']]
        n,frames=video_frames(row,plan['fixed_steps'])
        decoded.append(dict(case_id=case['case_id'],category=case['category'],frames=n,available_selected=len(frames),
            video=row['video'],video_sha256=sha(row['video'])))
    assert len(decoded)==4
    proof=dict(passed=True,CPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],
        actual_existing_video_decode=decoded,selection='First existing background-augmentation case per category, independent of success',
        new_GPU_jobs=0,new_rollouts=0,new_model_imports=0,extraction_of_new_videos='not run; requires strict actual120-row control admission')
    with (HERE/'CPU_preflight.json').open('x') as f:f.write(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof,indent=2))


if __name__=='__main__':main()
