"""Reapply the registered clean target-grasp definition to the executed commands."""
import csv
import sys
from pathlib import Path
from unittest.mock import patch
from research_week_20261204.joint_action_selection import physics as previous
from .fit import HERE,read,sha

def main(stage,out):
    if stage!='report':
        with patch.object(previous,'HERE',HERE):previous.run(int(stage),out)
        return
    base=HERE.parent/'causal_approach/replay_7551499'
    assert sha(base/'cases.csv')==read(base/'completed.json')['scores_sha256']
    with (base/'cases.csv').open() as f:native={r['case']:r for r in csv.DictReader(f) if r['method']=='observed'}
    rows=[]
    for i in range(10):
        with (out/f'task_{i:02d}/trials.csv').open() as f:rows+=list(csv.DictReader(f))
    assert len(rows)==len({(r['case'],r['arm']) for r in rows})==120
    grouped={}
    for r in rows:
        r['native_stable']=int(native[r['case']]['contact']!='');r['native_success']=int(native[r['case']]['success'])
        for kind in [r['category']]+(['OOD'] if r['category']!='Clean' else []):
            grouped.setdefault((kind,r['arm']),[]).append(r)
    summary=[]
    for (kind,arm),part in grouped.items():
        total=lambda k:sum(int(r[k]) for r in part)
        summary.append(dict(category=kind,arm=arm,n=len(part),stable=total('stable_target'),native_stable=total('native_stable'),
                            failed_after_grasp=sum(int(r['stable_target']) and not int(r['success']) for r in part),
                            failed_without_grasp=sum(not int(r['stable_target']) and not int(r['success']) for r in part)))
    previous.save_csv(out/'trials.csv',rows);previous.save_csv(out/'summary.csv',summary)
    text=['# 真实执行动作的独立物理重放','','120 条命令序列重新初始化后逐步执行，与原评测终止和任务结果一致。双指持续接触指定目标三步且随后 24 步内该物体移动至少 2 cm 计为稳定抓取。原生 40 条采用此前同定义的已验证记录。','',
        '| OOD 分支 | 稳定抓取 | 原生稳定抓取 | 抓取后仍失败 | 未出现抓取且失败 |','|---|---:|---:|---:|---:|']
    for r in summary:
        if r['category']=='OOD':text.append('| {arm} | {stable}/{n} | {native_stable}/{n} | {failed_after_grasp} | {failed_without_grasp} |'.format(**r))
    text+=['','多物体任务可能按不同顺序操作。这一抓取定义与任务完成分开计分。[逐案例](trials.csv) · [逐类统计](summary.csv)']
    (out/'findings.md').write_text('\n'.join(text)+'\n');print('\n'.join(text))
if __name__=='__main__':main(sys.argv[1],Path(sys.argv[2]))
