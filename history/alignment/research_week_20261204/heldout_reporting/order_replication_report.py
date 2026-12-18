"""Recheck the complete paired replica panel, then summarize and archive it."""

from collections import Counter
import csv
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from research_week_20261204.grasp_handoff.archive import publish
from . import order_replication as experiment
from .confirm_report import interval


HERE, read, sha, write = experiment.HERE, experiment.read, experiment.sha, experiment.write
OUT = HERE/'order_replication_results'


def group(rows):
    total = len(rows)
    native = sum(r['native'] for r in rows)
    router = sum(r['router'] for r in rows)
    gain = sum(r['router']>r['native'] for r in rows)
    loss = sum(r['router']<r['native'] for r in rows)
    assert router-native==gain-loss
    return dict(n=total, native=native, router=router, gain=gain, loss=loss,
                delta_points=100*(router-native)/total,
                task_cluster_interval=interval(rows,lambda r:r['router']-r['native']))


def summarize(rows):
    groups = {category:group([r for r in rows if r['category']==category]) for category in sorted({r['category'] for r in rows})}
    ood = [r for r in rows if r['category']!='Clean']
    groups['OOD seven'] = group(ood)
    groups['OOD six'] = group([r for r in ood if r['category']!='Language Instructions'])
    groups['OOD unknown environment'] = group([r for r in ood if not r['known_name']])
    clean = groups['Clean']
    for label in ('OOD seven','OOD six'):
        data = groups[label]
        gap = 100*(clean['router']/clean['n'] - data['router']/data['n'])
        data['router_clean_minus_ood_points'] = gap
        data['practical_targets'] = dict(ood_gain_at_least_10_points=data['delta_points']>=10,
                                         router_gap_at_most_10_points=gap<=10+1e-8,
                                         clean_decline_at_most_5_points=clean['delta_points']>=-5)
    return groups


def fields(order, meta, results):
    case = meta['case']
    return dict(order=order, case=case['case_id'], task=case['task_index'], category=case['category'],
                known_name=case.get('official_name_in_recorded_sources',False),
                actor=results['router']['choice'], **{a:int(r['success']) for a,r in results.items()},
                **{a+'_steps':r['steps'] for a,r in results.items()},
                **{a+'_seconds':read(Path(r['receipt']).with_name('metadata.json'))['seconds'] for a,r in results.items()},
                **{a+'_receipt':r['receipt'] for a,r in results.items()})


def report():
    assert not OUT.exists()
    lock = experiment.confirm.checked(experiment.LOCK)
    identity = sha(experiment.LOCK)
    parent = read(experiment.REPORT)
    assert parent['lock']==lock['parent'] and parent['true_rollouts']==480
    original = {r['case']:r for r in parent['rows']}
    files = {experiment.LOCK:identity}
    combined, groups = [], {}
    for order in ('0',*experiment.ORDERS):
        rows = []
        for cid, meta in sorted(lock['cases'].items()):
            reference = lock['references'][cid]
            if order=='0':
                verified = {arm: read(Path(path)) | {'receipt':path} for arm,path in reference['files'].items()}
                assert all(verified[a]['success']==original[cid][a] for a in experiment.ARMS)
            else:
                root = experiment.RUNS/f'order_{order}'
                checkpoint = lock['checkpoints'][order]['digest']
                verified = experiment.existing(root,meta['case'],identity,checkpoint,reference)
                assert set(verified)==set(experiment.ARMS)
                for record in verified.values():
                    p = Path(record['receipt'])
                    files[p] = sha(p)
                    files.update({p.with_name(k):v for k,v in record['assets'].items()})
            rows.append(fields(order,meta,verified))
        assert len(rows)==160 and set(Counter(r['category'] for r in rows).values())=={20}
        groups[order] = summarize(rows)
        combined.extend(rows)
    assert len(combined)==480
    assert all(len({row['actor'] for row in combined if row['case']==cid})==1 for cid in lock['cases'])
    groups['pooled'] = summarize(combined)
    OUT.mkdir()
    csv_path = OUT/'paired.csv'
    with csv_path.open('x',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(combined[0]))
        writer.writeheader()
        writer.writerows(combined)
    verified = OUT/'verified.json'
    write(verified,dict(lock=identity,parent=lock['parent'],original_panel_already_exposed=True,
                        paired_cases=len(lock['cases']),new_rollouts=lock['score_budget'],order_zero_rollouts_reused=320,
                        plus_training_inputs=0,optimizer_updates=0,groups=groups,csv_sha256=sha(csv_path)))
    files.update({p:sha(p) for p in (csv_path,verified)})
    bundle = OUT/'evidence.zip'
    with ZipFile(bundle,'x',ZIP_DEFLATED) as archive:
        index = {}
        for p,digest in files.items():
            assert sha(p)==digest
            name = str(p.relative_to(HERE))
            index[name] = digest
            archive.write(p,name)
        archive.writestr('SHA256.json',json.dumps(index,indent=2))
    with ZipFile(bundle) as archive:
        assert archive.testzip() is None
    print({o:{k:groups[o][k] for k in ('Clean','OOD seven','OOD six')} for o in groups},flush=True)
    publish(OUT,{str(p):sha(p) for p in (csv_path,verified,bundle)},'router_training_order_replication',
            'shared_receipt.json',reserved_bytes=512_000_000)


if __name__=='__main__':
    report()
