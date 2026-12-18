"""Verify and summarize the complete locked confirmation, including paired gaps."""

from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from research_week_20261204.grasp_handoff.archive import publish
from .confirm_execution import CONTROL_ARMS, HERE, LOCK, RUNS, checked, existing, sha, write


def interval(rows, statistic):
    tasks = sorted({r['task'] for r in rows})
    matrix = np.array([np.mean([statistic(r) for r in rows if r['task']==i]) for i in tasks])
    rng = np.random.default_rng(46)
    samples = matrix[rng.integers(0,len(tasks),(20000,len(tasks)))].mean(1)
    return (100*np.quantile(samples,[.025,.975])).tolist()


def group(rows):
    return dict(n=len(rows), successes={arm:sum(r[arm] for r in rows) for arm in CONTROL_ARMS},
                candidate_vs={ref:dict(gain=sum(r['candidate']>r[ref] for r in rows),
                                       loss=sum(r['candidate']<r[ref] for r in rows),
                                       delta_points=100*np.mean([r['candidate']-r[ref] for r in rows]),
                                       task_cluster_interval=interval(rows,lambda r:r['candidate']-r[ref]))
                              for ref in ('native','router')})


def gap_interval(clean, ood, arm):
    tasks = range(10)
    diff = np.array([np.mean([r[arm] for r in clean if r['task']==t]) -
                     np.mean([r[arm] for r in ood if r['task']==t]) for t in tasks])
    rng = np.random.default_rng(46)
    draws = diff[rng.integers(0,10,(20000,10))].mean(1)
    return (100*np.quantile(draws,[.025,.975])).tolist()


def report():
    lock, identity = checked(LOCK),sha(LOCK)
    checkpoint = lock['checkpoint']['digest']
    selected = lock['selection']['method']
    out = HERE/'confirmation_results'
    assert not out.exists()
    rows, files = [], {}
    for cid, meta in sorted(lock['records'].items()):
        case = meta['case']
        arms = existing(case,identity,checkpoint)
        assert set(arms)==set(CONTROL_ARMS) and arms['candidate']['method']==selected
        assert arms['native']['method']=='native' and arms['router']['method']=='router'
        for arm, entry in arms.items():
            if arm!='native' and entry['choice']=='native':
                assert entry['assets']['actions.npy']==arms['native']['assets']['actions.npy']
            p = Path(entry['receipt'])
            files[p] = sha(p)
            files.update({p.with_name(name): digest for name,digest in entry['assets'].items()})
        rows.append(dict(case=cid,task=case['task_index'],category=case['category'],
                         known_name=case.get('official_name_in_recorded_sources',False),
                         **{a:int(r['success']) for a,r in arms.items()},
                         **{a+'_time':r['seconds'] for a,r in arms.items()},
                         **{a+'_steps':r['steps'] for a,r in arms.items()},
                         **{a+'_reason':r['reason'] for a,r in arms.items()},
                         candidate_route=arms['candidate']['choice'],candidate_text_fallback=arms['candidate']['route']['raw_text_only'],
                         source=arms['candidate']['receipt']))
    groups = {k:[r for r in rows if r['category']==k] for k in sorted({r['category'] for r in rows})}
    assert Counter(r['category'] for r in rows)=={k:20 for k in groups}
    groups['OOD all seven'] = [r for r in rows if r['category']!='Clean']
    groups['OOD visual and physical'] = [r for r in groups['OOD all seven'] if r['category']!='Language Instructions']
    groups['OOD unknown name'] = [r for r in groups['OOD all seven'] if not r['known_name']]
    groups['OOD previously named'] = [r for r in groups['OOD all seven'] if r['known_name']]
    counts = {k:group(v) for k,v in groups.items()}
    gaps = {key:{arm:dict(gap_points=100*(np.mean([r[arm] for r in groups['Clean']])-np.mean([r[arm] for r in groups[key]])),
                               task_cluster_interval=gap_interval(groups['Clean'],groups[key],arm)) for arm in CONTROL_ARMS}
            for key in ('OOD all seven','OOD visual and physical')}
    out.mkdir()
    details = out/'paired.csv'
    with details.open('x',newline='') as handle:
        csvout = csv.DictWriter(handle,fieldnames=list(rows[0]))
        csvout.writeheader()
        csvout.writerows(rows)
    proof = out/'verified.json'
    write(proof,dict(lock=identity,checkpoint=checkpoint,selected=selected,results=counts,gaps=gaps,rows=rows,
                     true_rollouts=len(rows)*len(CONTROL_ARMS),plus_training_inputs=0,
                     wall_seconds_includes_render=True))
    files.update({p:sha(p) for p in (LOCK,proof,details)})
    bundle = out/'evidence.zip'
    manifest = {str(p.relative_to(HERE)):h for p,h in files.items()}
    with ZipFile(bundle,'x',ZIP_DEFLATED) as archive:
        for p,digest in sorted(files.items()):
            assert sha(p)==digest
            archive.write(p,p.relative_to(HERE))
        archive.writestr('SHA256.json',json.dumps(manifest,indent=2))
    with ZipFile(bundle) as archive:
        assert manifest==json.loads(archive.read('SHA256.json'))
        assert all(sha256(archive.read(member)).hexdigest()==digest for member,digest in manifest.items())
    publish(out,{str(p):sha(p) for p in (bundle,proof,details)},'post_route_long_confirmation','shared_receipt.json',
            reserved_bytes=512_000_000)
    print({k:v['successes'] for k,v in counts.items()},flush=True)


if __name__=='__main__':
    report()
