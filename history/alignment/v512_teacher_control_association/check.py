"""Pair archived DINOv3 teacher robustness and privileged native action recovery."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from v33.common import digest, now, sha, write


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PLAN = HERE/'plan.json'
VISION = ROOT/'v438_grasp_phase_teacher_transfer/verified.json'
ACTION = ROOT/'v479_action_key_value/verified.json'
RENDER = ROOT/'v325_temporal_background_causality/plan.json'
FAIL = ROOT/'v502_key_value_pairing/plan.json'


def read(path):
    return json.loads(Path(path).read_text())


def freeze():
    assert not PLAN.exists()
    vision,action,render,fail = map(read,(VISION,ACTION,RENDER,FAIL))
    vplan,aplan = (read(path.with_name('plan.json')) for path in (VISION,ACTION))
    assert vision['plan']==vplan['identity_sha256'] and action['plan']==aplan['identity_sha256']==fail['parent']
    assert vplan['source']==render['identity_sha256'] and vplan['parts']==aplan['parts']==render['parts']
    assert vplan['leads']==aplan['leads']==render['leads']==[32,16] and len(fail['hard_cases'])==23
    assert all(sha(p)==value for p,value in (vision['sources']|action['sources']).items())
    files = (Path(__file__),VISION,ACTION,RENDER,FAIL,VISION.with_name('plan.json'),ACTION.with_name('plan.json'))
    p = dict(cases=sorted(render['pairs']),common_failures=sorted(fail['hard_cases']),lead=16,
             teacher='DINOv3 edge magnitude, both existing metrics: negative texture/phase RMS and temporal cosine.',
             action='First four XYZ RMS improvement from simultaneously correcting native current keys and values with matched clean observations.',
             analysis='Rank association overall and after removing per-task means and original XYZ error ranks. Leave-one-task-out ranges are descriptive.',
             sources={str(f):sha(f) for f in files})
    p['identity_sha256'] = digest(p)
    write(PLAN,p)


def ranks(x):
    _,idx,counts = np.unique(x,return_inverse=True,return_counts=True)
    return (np.cumsum(counts) - (counts-1)/2)[idx]


def corr(a,b):
    a,b = a-a.mean(),b-b.mean()
    norm = np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/norm) if norm>1e-12 else None


def associations(group,feature):
    task = np.asarray([r['task'] for r in group])
    x,y,z = (ranks([r[k] for r in group]).copy() for k in (feature,'xyz_recovery','native_rms'))
    raw = corr(x,y)
    for t in np.unique(task):
        idx = task==t
        for c in (x,y,z):
            c[idx] -= c[idx].mean()
    within = corr(x,y)
    denominator = z@z
    if denominator>1e-12:
        x = x-z*(x@z)/denominator
        y = y-z*(y@z)/denominator
    return dict(raw=raw,within_task=within,adjusted=corr(x,y))


def run():
    p = read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(path)==h for path,h in p['sources'].items())
    vision,action = read(VISION)['rows']['v3'],read(ACTION)['rows']
    assert set(p['cases'])==set(vision) and {f'{c}:{t}' for c in vision for t in (32,16)}==set(action)
    rows = []
    for case in p['cases']:
        a = action[f"{case}:{p['lead']}"]
        v = vision[case]
        assert a['task']==v['task'] and a['case']==case
        metric = v['modes']['edge_magnitude']
        native = a['metrics']['native']['xyz_rms']
        corrected = a['metrics']['keys_and_values']['xyz_rms']
        r = dict(case=case,task=a['task'],native_rms=native,corrected_rms=corrected,xyz_recovery=native-corrected)
        for i,camera in enumerate(('external','wrist')):
            rate = (metric['same_far'][i]+metric['same_near'][i])/(2*metric['clean_phase_change'][i])
            r[f'{camera}_low_drift'] = -rate
            r[f'{camera}_direction'] = metric['direction'][i]
        assert all(np.isfinite(value) for key,value in r.items() if key!='case')
        rows.append(r)
    summary = {}
    for name,group in [('all',rows),('common_failure',[r for r in rows if r['case'] in p['common_failures']])]:
        tasks = sorted({r['task'] for r in group})
        results = {}
        for feature in ('external_low_drift','external_direction','wrist_low_drift','wrist_direction'):
            result = associations(group,feature)
            omit = [associations([r for r in group if r['task']!=t],feature)['adjusted'] for t in tasks]
            assert all(v is not None for v in omit)
            results[feature] = {**result,'adjusted_leave_task_out':[min(omit),max(omit)]}
        summary[name] = dict(cases=len(group),tasks=len(tasks),metrics=results)
    result = HERE/'verified.json'
    assert not result.exists()
    write(result,dict(utc=now(),plan=p['identity_sha256'],summary=summary,rows=rows,
                      optimizer_updates=0,new_rollouts=0,plus_training_inputs=0))
    print(summary,flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('freeze','run'))
    {'freeze':freeze,'run':run}[cli.parse_args().mode]()
