"""Four-policy comparison, always over the exact same case identifiers."""
import csv
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from research_week_20261204 import verified_development as audit

HERE = Path(__file__).resolve().parent
MODELS = ('parent', *audit.ARMS)
LABELS = ('共同起点', '无新增均值对齐', '任务均值', '图像教师')
GROUPS = {'Clean':'Clean', '全部扰动':'OOD', '光照':'Light Conditions', '背景':'Background Textures', '传感器':'Sensor Noise'}


def main():
    audit.main()
    snapshot = max((p for p in HERE.glob('*.json') if len(p.stem.split('_'))==3 and all(s.isdecimal() for s in p.stem.split('_'))),
                   key=lambda p:sum(map(int,p.stem.split('_'))))
    summary = audit.load(snapshot)
    records = {}
    manifest = audit.load(audit.HERE/'research_manifest.json')['existing_fixed_experiment']
    cases = audit.load(audit.STUDY/'training_plans/mean_none.json')['development']['cases']
    for arm,size in summary['rows_verified'].items():
        rows = {}
        for i in range(size//20):
            path = audit.STUDY/'evaluations'/arm/'development'/f'verified_shard{i}.json'
            assert audit.sha(path)==summary['sources'][str(path)]
            rows.update({r['case_id']:r for r in audit.load(path)['rows']})
        assert list(rows)==cases[:size]
        records[arm] = rows
    shared = [c for c in cases if all(c in r for r in records.values())]
    parent_path = audit.ALIGN/'v184_query_free_wrist_policy/development/summary.json'
    parent = {r['case_id']:r for r in audit.load(parent_path)['rows'] if r['arm']=='query_free_wrist_alignment'}
    assert set(parent)==set(cases) and {r['checkpoint_sha256'] for r in parent.values()}=={manifest['common_initialization']['receipt']['sha256']}
    parent_ref = audit.load(audit.ALIGN/'v184_query_free_wrist_policy/development/verified_paired_10k_clean20_plus120.json')
    # The summary paths supply videos and steps. Verify each outcome against the independently audited parent cases.
    comparison = summary['comparisons']['mean_none_vs_parent']['metrics']
    assert comparison['OOD']['n']==120 and sum(r['success'] for r in parent.values() if r['suite']=='plus')==comparison['OOD']['reference']
    assert parent_ref['checkpoints']['candidate']==manifest['common_initialization']['receipt']['sha256']
    for cid in cases:
        b = records['mean_none'][cid]
        expected = b['success']
        group = comparison['OOD' if b['suite']=='plus' else 'Clean']
        if cid in group['gains']: expected = False
        if cid in group['regressions']: expected = True
        assert bool(expected)==bool(parent[cid]['success'])
    records['parent'] = parent
    out = HERE/('joint_'+str(len(shared)))
    if (out/'findings.md').is_file():
        print(out)
        return
    assert shared
    rows = []
    for cid in shared:
        ref = parent[cid]
        row = dict(case=cid,task=ref['task_index'],category=ref['category'],suite=ref['suite'],start=ref['init_state_id'])
        for arm in MODELS:
            r = records[arm][cid]
            assert all(r[k]==ref[k] for k in ('task_index','category','suite','init_state_id','perturbation','policy_seed','protocol_sha256'))
            row[arm]=int(r['success'])
            row[arm+'_steps']=r['steps']
            row[arm+'_video']=r['video']
        rows.append(row)
    lines = ['# 四个策略在完全相同开局上的比较','',
             '| 场景 | '+' | '.join(LABELS)+' |','|---|---:|---:|---:|---:|']
    comparisons = {}
    for label,key in GROUPS.items():
        group=[r for r in rows if r['category']==key or (key=='OOD' and r['suite']=='plus')]
        if not group: continue
        lines.append('| '+label+' | '+' | '.join(f"{sum(r[k] for r in group)}/{len(group)}" for k in MODELS)+' |')
        comparisons[key] = {}
        for k in MODELS[:-1]:
            comparisons[key][k] = dict(gained=[r['case'] for r in group if r['mean_teacher']>r[k]],
                                       lost=[r['case'] for r in group if r['mean_teacher']<r[k]])
    plus = [r for r in rows if r['suite']=='plus']
    if plus:
        counts = Counter(r['task'] for r in plus)
        lines += ['',f'扰动案例覆盖 {len(counts)}/10 个任务。各任务开局数 '+ '，'.join(f'{t} 号 {n} 个' for t,n in sorted(counts.items()))+'。']
        for k,label in zip(MODELS[:-1], LABELS[:-1]):
            c = comparisons['OOD'][k]
            gain='、'.join(c['gained']) or '无'
            loss='、'.join(c['lost']) or '无'
            lines += ['',f'图像教师相对{label}新增成功 {len(c["gained"])} 例（{gain}），失去成功 {len(c["lost"])} 例（{loss}）。']
    lines += ['','开局、扰动与随机数规则配对，执行后的物理轨迹可分歧。此表仅含已经使用过的开发子集，按原协议顺序扩展。每个训练设置有一个 seed。','',
              '[逐例成败、步数和录像](cases.csv) · [同开局核验凭据](receipt.json)']
    with TemporaryDirectory(dir=HERE) as temp:
        d=Path(temp)/'report';d.mkdir()
        with (d/'cases.csv').open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        (d/'findings.md').write_text('\n'.join(lines)+'\n')
        (d/'receipt.json').write_text(json.dumps(dict(snapshot=snapshot.name,snapshot_sha256=audit.sha(snapshot),
            parent_summary_sha256=audit.sha(parent_path),common_cases=len(shared),paired_changes=comparisons,
            cases_sha256=audit.sha(d/'cases.csv')),indent=2))
        d.rename(out)
    print(out)


if __name__=='__main__':
    main()
