"""Summarize the same-controller visual-layout ablation."""

from .full_panel import CATEGORIES, HERE, read, sha, write
from .full_panel_gap import cluster_interval


def main():
    out = HERE/'mean_control_results'
    proof = out/'verified.json'
    result = read(proof)
    rows = result['rows']
    assert len(rows)==140 and result['plus_training_inputs']==0
    assert sha(out/'cases.csv')==result['csv']
    tables = []
    outcome_coverage = {}
    for category in (*CATEGORIES,'OOD'):
        group = [r for r in rows if r['category']==category or (category=='OOD' and r['category']!='Clean')]
        n = len(group)
        aggregate = result['tables'][category]
        assert aggregate['n']==n
        counts = {arm:sum(r[arm] for r in group) for arm in ('native','mean','retrieval')}
        assert all(aggregate[k]==v for k,v in counts.items())
        analysis = [dict(task=r['task'],native=r['mean'],retrieval=r['retrieval']) for r in group]
        interval = cluster_interval(analysis)
        delta = 100*(counts['retrieval']-counts['mean'])/n
        wins = aggregate['vision_vs_mean']['wins']
        losses = aggregate['vision_vs_mean']['losses']
        tables.append(dict(category=category,n=n,**counts,visual_minus_mean_pp=delta,
                           task_cluster_95pp=interval,gains=len(wins),losses=len(losses)))
        outcome_coverage[category] = dict(
            native_or_visual=sum(bool(r['native'] or r['retrieval']) for r in group),
            any_of_three=sum(bool(r['native'] or r['retrieval'] or r['mean']) for r in group),
            mean_only=[r['case'] for r in group if r['mean'] and not (r['native'] or r['retrieval'])])
    write(out/'descriptive_uncertainty.json',dict(tables=tables,source=sha(proof),
                                                 outcome_coverage=outcome_coverage,
                                                 scope='One frozen policy per arm, exposed development'))
    lines = [
        '# 同结构任务均值对照', '',
        '在固定 140 个开发开局上，任务均值组与 DINOv2 组共用原始 clean 示范库、示范选择器、腕部反馈、动作协议及原生 v184 回退。任务均值组在检索和轨迹调整两个位置都使用 clean 训练示范的任务平均布局。三组直接闭环成绩均已完成。', '',
        '| 场景 | v184 | 任务均值 | DINOv2 布局 | DINOv2 净差 | 配对赢 / 输 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for t in tables:
        row = [t['category'], *(f"{t[arm]}/{t['n']}" for arm in ('native','mean','retrieval')),
               f"{t['visual_minus_mean_pp']:+.2f} pp", f"{t['gains']} / {t['losses']}"]
        lines.append('| '+' | '.join(row)+' |')
    low, high = tables[-1]['task_cluster_95pp']
    coverage = outcome_coverage['OOD']
    lines += ['',f'对 OOD 的配对差按任务重采样，描述性 95% 区间为 {low:+.2f} 至 {high:+.2f} 个百分点。',
              f"事后检查有 {coverage['native_or_visual']}/120 个开局至少由原生或图像组之一完成，加入均值组后覆盖 {coverage['any_of_three']}/120。"
              f"均值独有的 {len(coverage['mean_only'])} 个成功提示互补性。这里使用已知成败统计覆盖上限。",
              '这是在已暴露开发清单上预先固定此次对照配置的机制分析。训练只使用原始 clean LIBERO-10 示范。正式保留集尚未打开。',
              '', '[逐个开局](cases.csv) · [重采样描述性结果](descriptive_uncertainty.json)']
    (out/'findings.md').write_text('\n'.join(lines)+'\n')
    print(tables,flush=True)


if __name__=='__main__':
    main()
