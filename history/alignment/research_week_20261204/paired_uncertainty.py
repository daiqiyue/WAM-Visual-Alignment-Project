"""Extend the verified final report with paired task-level intervals using the existing estimator."""
from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path

from v33.common import sha
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import paired

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / 'teacher_mean_alignment'
LOCK = json.loads((HERE / 'research_manifest.json').read_text())['existing_fixed_experiment']
GROUPS = ('Clean', 'OOD', 'Light Conditions', 'Background Textures', 'Sensor Noise')


def analyze(rows, pairs):
    cases = json.loads((STUDY / 'training_plans/mean_none.json').read_text())['development']['cases']
    arms = {a for pair in pairs for a in pair}
    assert len(cases) == len(set(cases)) == 140 and len(rows) == len(arms) * len(cases)
    for arm in arms:
        by_case = {r['case_id']:r for r in rows if r['arm'] == arm}
        assert by_case.keys() == set(cases)
        assert all(r['success'] in (0,1) and r['steps'] > 0 and
                   r['protocol_sha256'] == LOCK['locked_development_protocol'] for r in by_case.values())
    result = {}
    for group in GROUPS:
        selected = [r for r in rows if r['category'] == group or (group == 'OOD' and r['suite']=='plus')]
        result[group] = {}
        for control, arm in pairs:
            a = {r['case_id']:r for r in selected if r['arm']==arm}
            b = {r['case_id']:r for r in selected if r['arm']==control}
            assert a.keys() == b.keys()
            assert all(all(a[k][f] == b[k][f] for f in ('task_index','category','suite')) for k in a)
            per_task = 12 if group=='OOD' else (2 if group=='Clean' else 4)
            assert Counter(r['task_index'] for r in a.values()) == {i:per_task for i in range(10)}
            result[group][arm+'_vs_'+control] = dict(**paired(selected,control,arm),
                task_cluster_95pp=cluster_interval(selected,control,arm))
    return result


def main(historical):
    if historical:
        path=HERE.parent/'native_kv_alignment_followup/development/summary.json'
        old=json.loads(path.read_text())
        pairs=[('contact_native_15k','joint_current_kv')]
        result=analyze(old['rows'],pairs)
        for group in GROUPS:
            r=next(iter(result[group].values()))
            assert r['task_cluster_95pp']==old['metrics'][group]['task_cluster_95pp']
            assert r['net_percentage_points']==old['metrics'][group]['net_percentage_points']
        print('Five historical paired differences and their task-bootstrap intervals reproduced.', flush=True)
        return
    pointer=json.loads((STUDY/'LATEST.json').read_text())
    assert sha(pointer['path'])==pointer['sha256']
    report=json.loads(Path(pointer['path']).read_text())
    assert report['status']=='completed' and report['new_rollouts']==420
    rows=[]
    for path,expected in report['proof_sources'].items():
        if Path(path).name=='summary.json':
            assert sha(path)==expected
            data=json.loads(Path(path).read_text())
            if data.get('arm') in LOCK['arms'] and data.get('new_rollouts')==140:
                rows.extend(data['rows'])
    contrasts=analyze(rows,[('mean_none','mean_task'),('mean_none','mean_teacher'),('mean_task','mean_teacher')])
    for group in GROUPS:
        for key,result in contrasts[group].items():
            original=report['contrasts'][group][key]
            assert all(result[k]==original[k] for k in ('cases','net_percentage_points'))
            assert all(set(result[k])==set(original[k]) for k in ('wins','losses'))
    path=HERE/('paired_dev_intervals_CPU_'+os.environ['SLURM_JOB_ID']+'.json')
    with path.open('x') as stream:
        json.dump(dict(final_report_sha256=pointer['sha256'], contrasts=contrasts,
                       scope='One training seed, ten paired tasks, 10,000 task-block bootstrap draws. Exposed development subset. Intervals describe between-task variability conditional on this seed.'),stream,indent=2)


if __name__ == '__main__':
    parser=ArgumentParser()
    parser.add_argument('--historical-check',action='store_true')
    main(parser.parse_args().historical_check)
