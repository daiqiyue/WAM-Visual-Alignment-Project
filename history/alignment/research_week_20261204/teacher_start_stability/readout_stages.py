"""Separate the teacher's existing image mean, clean scaling and frozen regression on paired starts."""
from collections import defaultdict
from statistics import median
from types import SimpleNamespace
from pathlib import Path
import json
import os

import numpy as np
import torch

from .measure import ArchivedStart, CurrentTeacher, FrozenMeanReadout, HERE, DRIFT, STUDY, VIEWS
from .measure import csv_out, distance, load, rows, sha, live_allocation, verified

PREVIOUS=HERE/'GPU_7547653'


@torch.no_grad()
def main():
    job=live_allocation()['JobId']
    assert 'H100' in torch.cuda.get_device_name()
    torch.set_num_threads(int(os.environ['SLURM_CPUS_PER_TASK']))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    lock=load(HERE/'stages_plan.json')
    assert all(sha(Path(p))==s for p,s in lock['source_hashes'].items())
    old=load(PREVIOUS/'completed.json')
    assert old['encoded_camera_clips']==280 and sha(PREVIOUS/'cases.csv')==old['output_sha256']['cases.csv']
    manifest=load(HERE.parent/'research_manifest.json')['existing_fixed_experiment']
    ids=load(STUDY/'training_plans/mean_none.json')['development']['cases']
    cases=verified('mean_none',manifest,ids,{})
    files={r['case']:r for r in rows(DRIFT/'archived_inputs.csv')}
    teacher=CurrentTeacher()
    fit=FrozenMeanReadout(load(STUDY/'calibration_plan.json')['readout'],'cuda')
    assert teacher.original.timeline.causal_clip(0,1)==(0,0,0,0)
    stages={'encoder_mean':{},'ridge_input':{},'ridge_output':{}}
    for i,(cid,row) in enumerate(cases.items()):
        path=Path(row['metadata']).parent/'first_current_before_guard.npz'
        assert sha(path)==files[cid]['observation_sha256']
        with np.load(path,allow_pickle=False) as f:
            obs=SimpleNamespace(image=f['image'],wrist_image=f['wrist_image'])
        task=row['task_index']
        item=dict(episode_index=i,current_index=0,current=obs)
        x=teacher.current(item,ArchivedStart(i,obs)).mean(-2)
        standardized=torch.stack([(x[0,v]-fit.buffers[f'view{v}_task_x'][task])/fit.buffers[f'view{v}_x_scale'] for v in (0,1)])
        y=fit.target(x,[task])
        for key,tensor in [('encoder_mean',x[0]),('ridge_input',standardized),('ridge_output',y[0])]:
            stages[key][cid]=tensor.cpu().numpy()
    pairs=[]
    for t in rows(PREVIOUS/'cases.csv'):
        cid,clean,other=t['case'],t['clean'],t['other_clean']
        v=VIEWS.index(t['view'])
        for stage,features in stages.items():
            direct=distance(features[cid][v],features[clean][v])
            alt=distance(features[cid][v],features[other][v])
            scale=distance(features[clean][v],features[other][v])
            assert scale>0
            if stage=='ridge_output':
                assert all(a==float(b) for a,b in [(direct,t['target_shift']),(alt,t['other_start_distance']),(scale,t['target_clean_separation'])])
            pairs.append(dict(case=cid,clean=clean,other=other,category=t['category'],task=t['task'],view=t['view'],stage=stage,
                              shift=direct,other_distance=alt,separation=scale,ratio=direct/scale,correct=int(direct<alt),tie=int(direct==alt)))
    assert len(pairs)==720 and teacher.clips==280
    groups=defaultdict(list)
    for r in pairs:
        groups[r['category'],r['view'],r['stage']].append(r)
    summary=[];transitions=[]
    for (cat,view,stage),g in groups.items():
        assert len(g)==40
        summary.append(dict(category=cat,view=view,stage=stage,relative_shift=median(r['ratio'] for r in g),
                            correct=sum(r['correct'] for r in g),ties=sum(r['tie'] for r in g)))
        if stage!='ridge_output':
            b={r['case']:r for r in groups[cat,view,'ridge_output']}
            transitions.append(dict(category=cat,view=view,reference=stage,correct_only_before=sum(r['correct']>b[r['case']]['correct'] for r in g),
                                    correct_only_after=sum(r['correct']<b[r['case']]['correct'] for r in g),
                                    paired_median_ratio_change=median(b[r['case']]['ratio']-r['ratio'] for r in g)))
    out=HERE/('stages_GPU_'+job)
    out.mkdir()
    for name,data in [('cases',pairs),('summary',summary),('transitions',transitions)]:
        csv_out(out/(name+'.csv'),data)
    (out/'completed.json').write_text(json.dumps(dict(job=job,plan_sha256=sha(HERE/'stages_plan.json'),
        exact_terminal_distances=720,case_view_pairs=240,encoding_seconds=teacher.seconds,new_rollouts=0,policy_updates=0,
        output_sha256={p.name:sha(p) for p in out.glob('*.csv')}),indent=2))


if __name__=='__main__':
    main()
