"""Summarize only complete same-case replays, including late or missing snapshots."""
import csv,sys,json
from pathlib import Path
import numpy as np
from research_week_20261204.next_hand_supervision.run import read,digest,save_csv
HERE=Path(__file__).resolve().parent

def main(job):
    d=HERE/('CPU_'+job);rows=[];missing=[];verified=0
    for t in range(10):
        f=d/f'task_{t:02d}';p=read(f/'completed.json');verified+=len(p['checked']);missing+=p['missing']
        if p['cases_sha256']:
            assert digest(f/'cases.csv')==p['cases_sha256']
            with (f/'cases.csv').open() as file:rows.extend(csv.DictReader(file))
    assert verified+len(missing)==160
    if missing:save_csv(d/'excluded.csv',missing)
    if rows:save_csv(d/'combined.csv',rows)
    table=[];rng=np.random.default_rng(20261204)
    for group in ('clean','ood'):
        for at in (0,4,8,16):
            obs={}
            for r in rows:
                if (r['category']=='Clean')==(group=='clean') and int(r['at'])==at:
                    obs.setdefault((int(r['task']),r['case']),{})[r['arm']]=r
            for reference in ('state_only','native','dino_shuffled'):
                subset={k:v for k,v in obs.items() if {'dino',reference}.issubset(v)}
                if not subset:continue
                def delta(v,field):return float(v['dino'][field])-float(v[reference][field])
                diff=np.array([delta(v,'goal_cm') for v in subset.values()])
                tasks=np.array([np.mean([delta(v,'goal_cm') for (t,_),v in subset.items() if t==task]) for task in sorted({k[0] for k in subset})])
                bounds=np.quantile(tasks[rng.integers(len(tasks),size=(10000,len(tasks)))].mean(1),[.025,.975])
                if at==0:assert np.all(diff==0)
                table.append(dict(group=group,at=at,reference=reference,n=len(diff),dino_goal_cm=np.mean([float(v['dino']['goal_cm']) for v in subset.values()]),
                    mean_diff_cm=diff.mean(),task_equal_cm=tasks.mean(),lower_cm=bounds[0],upper_cm=bounds[1],nearer=int(np.sum(diff<0)),
                    pad_lower_delta_cm=np.mean([delta(v,'both_pad_lower_cm') for v in subset.values()]),pad_upper_delta_cm=np.mean([delta(v,'both_pad_upper_cm') for v in subset.values()])))
    if table:save_csv(d/'paired.csv',table)
    lines=['# 动作修正后的抓取接近程度','',f'有 {verified}/160 条归档轨迹复现原始起点、完整命令和终止成败。物体真值只在事后用来计分。下表为四步修正结束时的配对差，负数表示真实夹爪更靠近 clean 示范定义的接触位置。','',
           '| 环境 | 对照 | 案例 | DINOv2 减对照，cm | 等权任务 95% 区间 cm | 更靠近的案例 |','|---|---|---:|---:|---:|---:|']
    for r in table:
        if r['at']==4:lines.append(f"| {r['group']} | {r['reference']} | {r['n']} | {r['mean_diff_cm']:+.4f} | [{r['lower_cm']:+.4f}, {r['upper_cm']:+.4f}] | {r['nearer']}/{r['n']} |")
    lines+=['','每项任务的平均接触偏移从原始 clean 示范估计。该参照在独立示范上本身有 1.28 cm 的平均三维定位误差；此处适合比较同状态附近动作带来的相对移动。','',
            '[各时点及指垫距离](paired.csv) · [已记录的逐案例物理测量](combined.csv)']
    (d/'findings.md').write_text('\n'.join(lines)+'\n')
    (d/'summary.json').write_text(json.dumps(dict(verified=verified,missing=missing,matched_cases=len({r['case'] for r in rows}),new_rollouts=0),indent=2))
    print(verified,len(missing))
if __name__=='__main__':main(sys.argv[1])
