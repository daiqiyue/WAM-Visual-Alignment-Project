"""Test a clean-calibrated two-camera edge score on archived first observations."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from v450_reset_camera_geometry import probe as edge
from v454_task_identity_audit import audit as identity


ROOT = Path(__file__).resolve().parent
PLAN = ROOT/'plan.json'
CAL = ROOT/'clean_calibration.json'
MAPPING = identity.ROOT/'task_identity.json'
SOURCE = edge.SOURCE
read, sha, write = identity.read, identity.sha, identity.write


def freeze():
    source, mapping = read(SOURCE), read(MAPPING)
    p = read(edge.PLAN)
    paths = [Path(__file__), Path(edge.__file__), SOURCE, MAPPING, edge.PLAN]
    clips = source['train'] + source['calibration'] + p['held']
    video = {str(edge.path_for(p['repo'], r['episode'], v)) for r in clips for v in edge.VIEWS}
    starts = []
    for r in source['starts']:
        actual = mapping['cases'][r['case']]
        assert actual['benchmark_task'] == r['task']
        task = mapping['benchmark_to_training'][str(r['task'])]
        starts.append(dict(**r, reference_task=task['train_task'], instruction=task['instruction']))
    assert len(starts)==140 and len(source['calibration'])==10
    files = {str(f):sha(f) for f in paths}
    files.update({f:source['sources'][f] for f in sorted(video | {r['observation'] for r in starts})})
    write(PLAN,dict(sources=files,repo=p['repo'],train=source['train'],calibration=source['calibration'],
        held=p['held'],starts=starts,score='Minimum of the two instruction-matched static-edge cosine scores.',
        threshold='Lower empirical tenth percentile on ten original clean first frames, determined before scoring simulation.',
        readout='Clean alert count, each Plus category alert count, true-versus-clean rank discrimination. No policy selection.',
        updates=0,plus_fit_inputs=0,new_rollouts=0))
    print('INSTRUCTION_EDGE_GATE_LOCKED',sha(PLAN),flush=True)


def score(pair, bank):
    values = [edge.inner(edge.gradient(image)[mask], target[mask])
              for image, (_,target,mask) in zip(pair,bank,strict=True)]
    assert len(values)==2 and all(np.isfinite(values))
    return dict(exterior=values[0],wrist=values[1],weakest=min(values))


def auc(ood, clean):
    pair = [(a['weakest'],b['weakest']) for a,b in product(ood,clean)]
    return float(np.mean([(x<y)+.5*(x==y) for x,y in pair]))


def run():
    p=read(PLAN)
    train_paths={str(edge.path_for(p['repo'], r['episode'], v)) for r in p['train'] for v in edge.VIEWS}
    later={r['observation'] for r in p['starts']}
    assert not train_paths & later
    assert all(sha(Path(f))==h for f,h in p['sources'].items() if f not in later)
    banks={}
    for task in range(10):
        images=[edge.frames(p['repo'],r['episode']) for r in p['train'] if r['task']==task]
        assert len(images)==6
        banks[task]=[edge.profile([a[i] for a in images]) for i in range(2)]
    calibration=[dict(episode=r['episode'],task=r['task'],**score(edge.frames(p['repo'],r['episode']),banks[r['task']])) for r in p['calibration']]
    threshold=float(np.quantile([r['weakest'] for r in calibration], .1, method='lower'))
    write(CAL,dict(plan=sha(PLAN),threshold=threshold,only_original_clean=True,calibration=calibration))
    held=[dict(episode=r['episode'],task=r['task'],**score(edge.frames(p['repo'],r['episode']),banks[r['task']])) for r in p['held']]
    rows=[]
    for r in p['starts']:
        f=Path(r['observation'])
        assert sha(f)==p['sources'][str(f)]
        with np.load(f,allow_pickle=False) as data:
            assert str(data['instruction'].item())==r['instruction']
            pair=tuple(data[v] for v in edge.VIEWS)
        rows.append(dict(case=r['case'],category=r['category'],benchmark_task=r['task'],reference_task=r['reference_task'],
                         **score(pair,banks[r['reference_task']])))
    assert len(rows)==140 and len(held)==51
    clean=[r for r in rows if r['category']=='Clean']
    groups={'independent_clean_demos':held,**{cat:[r for r in rows if r['category']==cat] for cat in ('Clean','Light Conditions','Background Textures','Sensor Noise')}}
    summaries={g:dict(count=len(v),alert=sum(r['weakest']<threshold for r in v),
             median=float(np.median([r['weakest'] for r in v])),auroc_vs_sim_clean=auc(v,clean) if g not in ('Clean','independent_clean_demos') else None) for g,v in groups.items()}
    write(ROOT/'completed.json',dict(plan=sha(PLAN),calibration=sha(CAL),summary=summaries,dev_rows=rows,held=held,
         model_updates=0,new_rollouts=0,plus_fit_inputs=0))
    print('INSTRUCTION_EDGE_GATE_MEASURED',threshold,summaries,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','run'))
    {'freeze':freeze,'run':run}[cli.parse_args().stage]()
