"""Report a paired mechanism comparison on the completed order-zero panel."""

import csv
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from research_week_20261204.grasp_handoff.archive import publish
from . import mean_layout_control as experiment
from .confirm_report import interval


HERE, read, sha, write = experiment.HERE, experiment.read, experiment.sha, experiment.write
OUT = HERE/'mean_layout_control_results'


def group(rows):
    assert rows
    image = sum(r['image'] for r in rows)
    mean = sum(r['mean'] for r in rows)
    wins = [r['case'] for r in rows if r['image']>r['mean']]
    losses = [r['case'] for r in rows if r['image']<r['mean']]
    assert len(wins)-len(losses)==image-mean
    active = [r for r in rows if r['actor']=='retrieval']
    return dict(n=len(rows),image=image,mean=mean,native=sum(r['native'] for r in rows),
                image_minus_mean_points=100*(image-mean)/len(rows),
                task_cluster_interval=interval(rows,lambda r:r['image']-r['mean']),
                wins=wins,losses=losses,retrieval_cases=len(active),
                donor_changed=sum(r['mean_donor']!=r['visual_donor'] for r in active),
                real_mean_rollouts=sum(r['real_mean_rollout'] for r in rows),
                reused_mean_rollouts=sum(not r['real_mean_rollout'] for r in rows))


def report():
    assert not OUT.exists()
    plan, identity = experiment.confirm.checked(experiment.LOCK),sha(experiment.LOCK)
    parent = read(experiment.replica.LOCK)
    assert sha(experiment.replica.LOCK)==plan['baseline']
    reference = read(experiment.replica.REPORT)
    assert reference['lock']==parent['parent'] and reference['true_rollouts']==480
    expected = {r['case']:r for r in reference['rows']}
    real = {cid for shard in plan['shards'].values() for cid in shard}
    active = set(plan['active'])
    assert active < real and len(real)==plan['new_trajectories'] and len(real-active)==1
    rows = []
    files = {experiment.LOCK:identity}
    for cid, cell in sorted(parent['cases'].items()):
        case = cell['case']
        original = experiment.reference(parent,cid)
        assert all(original[arm]['success']==expected[cid][arm] for arm in ('native','router'))
        layout = dict(mean_donor=None,visual_donor=None,both_layouts=None)
        if cid in real:
            controlled = experiment.existing(case,cid,identity,plan['checkpoint']['digest'],original)
            assert controlled is not None and (controlled['choice']=='retrieval')==(cid in active)
            layout = controlled['layout']
            p = Path(controlled['receipt'])
            diagnostic = Path(controlled['layout_input'])
            files.update({p:sha(p),diagnostic:sha(diagnostic)})
            files.update({p.with_name(k):v for k,v in controlled['assets'].items()})
        else:
            assert original['router']['choice']=='native'
            experiment.confirm.original.assert_same_trajectory(original['native'],original['router'])
            controlled = original['router']
        xy = None
        if layout['both_layouts']:
            delta = np.subtract(layout['both_layouts']['mean'],layout['both_layouts']['visual'])
            xy = 100*float(np.linalg.norm(delta[:,:2],axis=1).mean())
        rows.append(dict(case=cid,category=case['category'],task=case['task_index'],actor=original['router']['choice'],
                         native=int(original['native']['success']),image=int(original['router']['success']),
                         mean=int(controlled['success']),real_mean_rollout=cid in real,mean_donor=layout['mean_donor'],
                         visual_donor=layout['visual_donor'],layout_mean_xy_delta_cm=xy,
                         image_receipt=original['router']['receipt'],mean_receipt=controlled['receipt']))
    assert len(rows)==160 and sum(r['real_mean_rollout'] for r in rows)==112
    groups = {k:group([r for r in rows if r['category']==k]) for k in sorted({r['category'] for r in rows})}
    ood = [r for r in rows if r['category']!='Clean']
    groups['OOD seven'] = group(ood)
    groups['OOD six'] = group([r for r in ood if r['category']!='Language Instructions'])
    groups['OOD retrieval'] = group([r for r in ood if r['case'] in active])
    groups['Clean retrieval'] = group([r for r in rows if r['category']=='Clean' and r['case'] in active])
    OUT.mkdir()
    csv_path = OUT/'paired.csv'
    with csv_path.open('x',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = OUT/'verified.json'
    write(result,dict(lock=identity,new_mean_rollouts=len(real),reused_mean_rollouts=len(rows)-len(real),
                      reused_original_comparison_rollouts=320,paired_cases=len(rows),groups=groups,
                      plus_training_inputs=0,optimizer_updates=0,scope=plan['scope'],csv_sha256=sha(csv_path)))
    files.update({p:sha(p) for p in (csv_path,result)})
    bundle = OUT/'evidence.zip'
    with ZipFile(bundle,'x',ZIP_DEFLATED) as archive:
        index = {}
        for path,digest in files.items():
            assert sha(path)==digest
            name = str(path.relative_to(HERE))
            archive.write(path,name)
            index[name] = digest
        archive.writestr('SHA256.json',json.dumps(index,indent=2))
    with ZipFile(bundle) as archive:
        assert archive.testzip() is None
    print({k:{'image':v['image'],'mean':v['mean'],'n':v['n'],'changed':v['donor_changed']}
           for k,v in groups.items()},flush=True)
    publish(OUT,{str(p):sha(p) for p in (csv_path,result,bundle)},'router_mean_layout_control',
            'shared_receipt.json',reserved_bytes=512_000_000)


if __name__=='__main__':
    report()
