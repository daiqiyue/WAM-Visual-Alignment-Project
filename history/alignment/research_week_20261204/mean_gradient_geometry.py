"""Compare two fixed auxiliary targets at identical held-out model states."""
import csv
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch
import torch.nn.functional as F

from case_exposure import HERE, read, sha
from teacher_mean_alignment.objective import FrozenMeanReadout

STUDY = HERE.parent / 'teacher_mean_alignment'
ARMS = ('mean_none', 'mean_task', 'mean_teacher')
OFFSETS = (0, 16, 1000, 2000, 5000)


def validation_files(arm, sources):
    result = {}
    for entry in read(STUDY / f'{arm}_resume.json')['history']:
        segment = read(entry['path'])
        assert sha(entry['path']) == entry['sha256'] and segment['arm'] == arm
        for receipt in segment['validation_files']:
            path = Path(receipt['path'])
            offset = int(path.stem.split('_')[-1]) - 10000
            if offset in OFFSETS:
                assert offset not in result and sha(path) == receipt['sha256']
                sources[str(path)] = receipt['sha256']
                result[offset] = read(path)['windows']
    assert set(result) == set(OFFSETS)
    return result


def save_csv(path, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    import json

    torch.set_num_threads(2)
    plan = read(STUDY / 'calibration_plan.json')
    source = plan['feature_asset']
    assert sha(source['path']) == source['sha256']
    sources = {source['path']: source['sha256'], plan['readout']['path']: plan['readout']['sha256']}
    for p in (Path(__file__), STUDY/'training_core.py', STUDY/'objective.py', STUDY/'calibration_plan.json'):
        sources[str(p)] = sha(p)
    model = FrozenMeanReadout(plan['readout'], 'cpu')
    val = [i for i,s in enumerate(plan['feature_specs']) if s['spec']['split']=='validation']
    cases = [plan['feature_specs'][i] for i in val]
    assert len(val) == 142 and len({r['spec']['episode_index'] for r in cases}) == 71
    tasks = [s['spec']['task_index'] for s in cases]
    with np.load(source['path'], allow_pickle=False) as a:
        teacher = torch.from_numpy(a['teacher_mean'][val])
        pooled = torch.from_numpy(a['native_mean'][val].transpose(0,2,1,3,4).copy()).requires_grad_()
    z = model.normalize_student(pooled, tasks)
    target = model.target(teacher,tasks)
    assert z.shape == target.shape == (142,2,4,2,768)
    # A common positive scalar multiplies both gradients. Angles and ratios
    # are invariant to group size, the global loss weight and batch averaging.
    losses = [z.square().mean(), (z-target).square().mean()]
    task_raw, teacher_raw = [torch.autograd.grad(loss, pooled, retain_graph=True)[0].flatten(2) for loss in losses]
    def metrics(g,h):
        return F.cosine_similarity(g,h,dim=-1), h.norm(dim=-1)/g.norm(dim=-1)
    raw_cos, raw_ratio = metrics(task_raw,teacher_raw)
    direct_cos, direct_ratio = metrics(z.detach().flatten(2),(z-target).detach().flatten(2))
    target_energy = target.double().square().flatten(2).mean(-1)
    rows=[]
    for arm in ARMS:
        for offset, windows in sorted(validation_files(arm,sources).items()):
            assert len(windows) == len(cases)
            for i,(w,spec) in enumerate(zip(windows,cases)):
                t = spec['spec']
                assert (w['episode'],w['index'],w['key']) == (t['episode_index'],spec['index'],f"episode{t['episode_index']}:frame{t['frame']}")
                for v,view in enumerate(('external','wrist')):
                    a,b = w['task_mean_MSE'][v], w['teacher_mean_MSE'][v]
                    # Polarization of the two residuals (z and z-target).
                    cosine = (a+b-float(target_energy[i,v]))/(2*(a*b)**0.5)
                    ratio = (b/a)**0.5
                    assert a>0 and b>0 and abs(cosine)<=1.00001
                    def add(space,c,r):
                        rows.append(dict(arm=arm,offset=offset,window=w['key'],episode=w['episode'],task=t['task_index'],
                                         view=view,space=space,cosine=float(c),teacher_to_task_norm=float(r)))
                    add('normalized_pooled_KV',cosine,ratio)
                    if offset==0:
                        assert abs(cosine-direct_cos[i,v].item())<2e-5 and abs(ratio-direct_ratio[i,v].item())<2e-5
                        if arm==ARMS[0]:
                            add('raw_pooled_KV',raw_cos[i,v],raw_ratio[i,v])
    groups=defaultdict(lambda:defaultdict(list))
    for r in rows:
        groups[r['arm'],r['offset'],r['view'],r['space']][r['episode']].append(r)
    table=[]
    for (arm,offset,view,space),episodes in groups.items():
        assert len(episodes)==71 and all(len(v)==2 for v in episodes.values())
        cs=[mean(w['cosine'] for w in ws) for ws in episodes.values()]
        rs=[mean(w['teacher_to_task_norm'] for w in ws) for ws in episodes.values()]
        table.append(dict(arm=arm,offset=offset,view=view,space=space,episodes=len(cs),
                          median_episode_cosine=median(cs),positive_episode_cosines=sum(c>0 for c in cs),
                          median_episode_teacher_to_task_norm=median(rs),teacher_norm_smaller_episodes=sum(r<1 for r in rs)))
    out=HERE/('gradient_geometry_CPU_'+os.environ['SLURM_JOB_ID'])
    out.mkdir()
    save_csv(out/'windows.csv',rows)
    save_csv(out/'by_episode_summary.csv',table)
    (out/'source_hashes.json').write_text(json.dumps(sources,indent=2)+'\n')
    print(json.dumps([r for r in table if r['space']=='raw_pooled_KV' or (r['arm']=='mean_teacher' and r['offset']==5000)],indent=2))


if __name__=='__main__':
    main()
