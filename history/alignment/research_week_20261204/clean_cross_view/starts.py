"""Test frozen clean cross-view coordinates on archived development starts, without policy execution."""
import csv
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import numpy as np
import torch

from research_week_20261204.teacher_start_stability.measure import ArchivedStart, CurrentTeacher, FrozenMeanReadout, DRIFT, STUDY, VIEWS, live_allocation, verified
from research_week_20261204.teacher_start_stability.measure import distance
from .measure import HERE, N, PRIOR, read, save_csv, sha, transform_views


@torch.no_grad()
def main():
    job = live_allocation()['JobId']
    assert 'H100' in torch.cuda.get_device_name()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    lock = read(HERE/'starts_plan.json')
    assert all(sha(p)==h for p,h in lock['sources'].items())
    prior = read(PRIOR/'plan.json')
    for p in (prior['features'],prior['readout'],prior['windows']):
        assert sha(p)==prior['sources'][p]
    proposal = read(HERE/'plan.json')
    train = read(prior['windows'])['samples'][:N]
    assert all(r['spec']['split']=='train' for r in train)
    tasks = np.array([r['spec']['task_index'] for r in train])
    phases = np.array([r['phase'] for r in train])
    manifest = read(HERE.parent/'research_manifest.json')['existing_fixed_experiment']
    ids = read(STUDY/'training_plans/mean_none.json')['development']['cases']
    records = verified('mean_none',manifest,ids,{})
    archive = {r['case']:r for r in csv.DictReader((DRIFT/'archived_inputs.csv').open())}
    old = list(csv.DictReader((HERE.parent/'teacher_start_stability/stages_GPU_7547821/cases.csv').open()))
    old = [r for r in old if r['stage']=='ridge_input']
    assert len(old)==240 and len(ids)==140
    positions = {k:i+N for i,k in enumerate(ids)}
    with np.load(prior['features']) as raw, np.load(prior['readout']) as fit:
        teacher = raw['teacher_mean'][:N].astype(np.float64)
        views = [(teacher[:,v]-fit[f'view{v}_task_x'][tasks])/fit[f'view{v}_x_scale'] for v in range(2)]
    # Fit ONLY on clean rows. transform_views uses the first N rows for every covariance and mean.
    model = CurrentTeacher()
    target = FrozenMeanReadout(read(STUDY/'calibration_plan.json')['readout'],'cuda')
    assert model.original.timeline.causal_clip(0,1)==(0,0,0,0)
    observations = []
    for i,cid in enumerate(ids):
        row = records[cid]
        p = Path(row['metadata']).parent/'first_current_before_guard.npz'
        assert sha(p)==archive[cid]['observation_sha256']
        with np.load(p) as f:
            obs = SimpleNamespace(image=f['image'],wrist_image=f['wrist_image'])
        raw = model.current(dict(episode_index=i,current_index=0,current=obs),ArchivedStart(i,obs)).mean(-2)
        observations.append(np.stack([((raw[0,v]-target.buffers[f'view{v}_task_x'][row['task_index']])
                                       / target.buffers[f'view{v}_x_scale']).cpu().numpy() for v in range(2)]))
    assert model.clips==280
    joined = [np.concatenate([views[v],np.asarray(observations)[:,v]],axis=0) for v in range(2)]
    modes = {'full_teacher':joined,**transform_views(joined,tasks,phases,proposal)}
    byid = {r['case']:r for r in old}
    rows = []
    tests = 0
    for name, vectors in modes.items():
        fused = [v/np.sqrt(np.square(v[:N]-v[:N].mean(0)).sum()/N) for v in vectors]
        for v,view in enumerate((*VIEWS,'joint')):
            x = vectors[v] if v<2 else np.concatenate(fused,axis=1)
            refs = [r for r in old if r['view']==view] if v<2 else list(byid.values())
            for r in refs:
                i,j,k = [positions[r[key]] for key in ('case','clean','other')]
                d,alt,sep = distance(x[i],x[j]),distance(x[i],x[k]),distance(x[j],x[k])
                assert sep>0
                if name=='full_teacher' and v<2:
                    assert [d,alt,sep]==[float(r[k]) for k in ('shift','other_distance','separation')]
                    tests+=3
                rows.append(dict(method=name,view=view,task=r['task'],category=r['category'],case=r['case'],
                                 correct_clean=r['clean'],other_clean=r['other'],direct=d,alternative=alt,clean_distance=sep,
                                 correct=int(d<alt),tie=int(d==alt),relative_drift=d/sep))
    assert tests==720 and len(rows)==1440
    summary=[]
    for mode in modes:
        for v in (*VIEWS,'joint'):
            for cat in sorted({r['category'] for r in old}):
                group = [r for r in rows if (r['method'],r['view'],r['category'])==(mode,v,cat)]
                assert len(group)==40
                summary.append(dict(method=mode,view=v,category=cat,n=len(group),correct=sum(r['correct'] for r in group),
                                    ties=sum(r['tie'] for r in group),median_relative_drift=median(r['relative_drift'] for r in group)))
    out=HERE/('starts_GPU_'+job)
    out.mkdir()
    save_csv(out/'cases.csv',rows)
    save_csv(out/'summary.csv',summary)
    (out/'completed.json').write_text(json.dumps(dict(plan_sha256=sha(HERE/'starts_plan.json'),sources_verified=True,
        train_windows=N,training_Plus_inputs=0,exact_reference_distances=tests,archived_camera_clips=model.clips,
        enc_seconds=model.seconds,policy_updates=0,new_rollouts=0,files={p.name:sha(p) for p in out.glob('*.csv')}),indent=2))
    print([r for r in summary if r['view']=='joint'],flush=True)


if __name__=='__main__':
    main()
