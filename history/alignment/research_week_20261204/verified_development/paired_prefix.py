"""Publish new verified case comparisons as sequential holdout-free development shards finish."""
import csv
import json
from pathlib import Path
import tempfile

from research_week_20261204 import verified_development as audit

NAMES = {'mean_none':'无新增均值对齐', 'mean_task':'任务均值', 'mean_teacher':'图像教师'}
LABELS = ('Clean', '全部扰动', '光照', '背景纹理', '传感器')
HERE = Path(__file__).resolve().parent


def report():
    audit.main()
    snapshot = max((p for p in HERE.glob('[0-9]*.json') if p.stem.count('_')==2
                    and all(k.isdecimal() for k in p.stem.split('_'))),
                   key=lambda p: sum(map(int,p.stem.split('_'))))
    out = HERE / ('paired_' + snapshot.stem)
    if (out / 'findings.md').exists():
        return out
    results = audit.load(snapshot)
    counts = results['rows_verified']
    # Read only the already hashed shard receipts that were used in this exact snapshot.
    records = {}
    for arm, count in counts.items():
        items = {}
        folder = audit.STUDY/'evaluations'/arm/'development'
        for idx in range(count//20):
            proof = folder/f'verified_shard{idx}.json'
            assert audit.sha(proof) == results['sources'][str(proof)]
            for r in audit.load(proof)['rows']:
                assert r['case_id'] not in items
                items[r['case_id']]=r
        assert len(items)==count
        records[arm]=items
    lines=['# 同一开局上的开发评测','',
           f'已独立核验 {sum(counts.values())}/420 条 rollout。每组锁定 20 个 clean 和 120 个扰动开局。每个对比仅统计双方都跑完的案例。早期分片按任务顺序执行，前缀的任务分布会变化。']
    rows=[]
    for arm in ('mean_task','mean_teacher'):
        ours=results['comparisons'][arm+'_vs_parent']['metrics']
        if not ours['Clean']['n']:
            lines+=['',f'{NAMES[arm]}尚无审核完成的闭环结果。']
            continue
        baseline=results['comparisons'][arm+'_vs_mean_none']['metrics']
        lines+=['',f'## {NAMES[arm]}','',
                '| 场景 | 共同起点 | 同预算无新增均值对齐 | '+NAMES[arm]+' | 相对同预算新增 / 失去 |',
                '|---|---:|---:|---:|---:|']
        for label,key in zip(LABELS,audit.CATEGORIES):
            a,b=ours[key],baseline[key]
            assert a['n']==b['n'] and a['candidate']==b['candidate']
            n=a['n']
            if n:
                lines.append(f"| {label} | {a['reference']}/{n} | {b['reference']}/{n} | {b['candidate']}/{n} | {len(b['gains'])} / {len(b['regressions'])} |")
        m=baseline['OOD']
        if m['n']:
            start=ours['Clean']; assert start['n']==20
            needed=max(0,6*start['candidate']-12)
            possible=m['candidate']+120-m['n']
            lines+=['',f"按当前 clean 成功数计算，要把 OOD 差距控制在 10 个百分点以内，至少需 {needed}/120。余下 {120-m['n']} 例即使全部成功，本组也最多 {possible}/120。"]
        for reference in ('mean_none','mean_task'):
            if reference==arm:
                continue
            pairs=results['comparisons'][arm+'_vs_'+reference]
            for key in ('Clean','OOD'):
                m=pairs['metrics'][key]
                if not m['n']:
                    continue
                wins='、'.join(m['gains']) or '无'
                losses='、'.join(m['regressions']) or '无'
                lines+=['',f"与{NAMES[reference]}配对的 {key} 案例共 {m['n']} 个。新增成功 {wins}。失去成功 {losses}。"]
            for cid,r in records[arm].items():
                if cid not in records[reference]:
                    continue
                c=records[reference][cid]
                rows.append(dict(case=cid,task=r['task_index'],category=r['category'],candidate=arm,control=reference,
                                 candidate_success=r['success'],control_success=c['success'],candidate_steps=r['steps'],
                                 control_steps=c['steps'],candidate_reason=r['termination_reason'],control_reason=c['termination_reason'],
                                 candidate_video=r['video'],control_video=c['video']))
    lines+=['',f'[逐例结果和双方录像](cases.csv) · [固定协议及来源校验](../{snapshot.name})']
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        work=Path(tmp)/'report'
        work.mkdir()
        with (work/'cases.csv').open('x',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        (work/'findings.md').write_text('\n'.join(lines)+'\n')
        work.rename(out)
    return out


if __name__=='__main__':
    print(report())
