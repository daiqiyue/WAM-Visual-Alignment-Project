"""Compare the locked no-mean endpoint with its initialization and earlier reference-only run."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from research_week_20261204.paired_uncertainty import analyze,GROUPS
from research_week_20261204.verified_development import verified,shared_scores

HERE=Path(__file__).resolve().parent
WEEK=HERE.parent
ALIGN=WEEK.parent
STUDY=ALIGN/'teacher_mean_alignment'
OLD=ALIGN/'policy_reference_alignment'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def main():
    lock=read(WEEK/'research_manifest.json')['existing_fixed_experiment']
    train=read(STUDY/'training_plans/mean_none.json'); oldtrain=read(OLD/'training_plans/reference_control.json')
    cases=train['development']['cases']; assert len(set(cases))==len(cases)==140
    assert oldtrain['initialization']==train['initialization']==lock['common_initialization']
    assert oldtrain['reference_weight']==train['reference_weight']==1
    oldproof=read(OLD/'reference_control_training_verified.json')
    assert oldproof['full5000_schedule_exact'] and oldproof['plan']==oldtrain['identity_sha256']
    ptr=read(STUDY/'mean_none_TRAINING_VERIFIED.json');assert sha(ptr['path'])==ptr['sha256']
    fresh=read(ptr['path']);assert fresh['full20000_schedule_exact'] and fresh['plan']==train['identity_sha256']
    newfile=STUDY/'evaluations/mean_none/development/summary.json'; oldfile=OLD/'evaluations/reference_control/development/summary.json'
    parfile=ALIGN/'v184_query_free_wrist_policy/development/verified_paired_10k_clean20_plus120.json'
    new=read(newfile);old=read(oldfile);parent=read(parfile)
    sources={str(p):sha(p) for p in (newfile,oldfile,parfile,HERE/'report.py',WEEK/'research_manifest.json',
             STUDY/'training_plans/mean_none.json',OLD/'training_plans/reference_control.json',Path(ptr['path']),
             OLD/'reference_control_training_verified.json')}
    for val in [new,old]:
        assert all(sha(p)==h for p,h in val['proof_sources'].items());sources.update(val['proof_sources'])
    actual=verified('mean_none',lock,cases,sources);assert list(actual)==cases and list(actual.values())==new['rows']
    assert parent['checkpoints']['candidate']==lock['common_initialization']['receipt']['sha256']
    groups={'start':{r['case_id']:dict(r,arm='start',success=r['candidate'],steps=r['candidate_steps'],video=r['candidate_video']) for r in parent['rows']},
            'old_5k':{r['case_id']:dict(r,arm='old_5k') for r in old['rows'] if r['arm']=='reference_control'},'mean_none':actual}
    assert all(set(rs)==set(cases) for rs in groups.values())
    common=groups['start']; earlier=groups['old_5k']
    assert {r['checkpoint_sha256'] for r in earlier.values()}=={oldproof['result']['checkpoint']['sha256']}
    assert {r['checkpoint_sha256'] for r in actual.values()}=={fresh['result']['checkpoint']['sha256']}
    for rs in (common,earlier):
        shared_scores(rs,actual)
    scores=analyze([r for g in groups.values() for r in g.values()],[('start','mean_none'),('old_5k','mean_none'),('start','old_5k')])
    percase=[];counts=[];taskrows=[]
    for cid in cases:
        a=actual[cid];b=earlier[cid];c=common[cid]
        for z in (a,b):
            assert sha(z['metadata'])==z['metadata_sha256'] and Path(z['video']).stat().st_size>0
        assert Path(c['video']).stat().st_size>0
        percase.append(dict(case_id=cid,task_index=a['task_index'],task=a['task'],category=a['category'],perturbation=a['perturbation'],
            initial_state=a['init_state_id'],policy_seed=a['policy_seed'],parent=c['success'],prior_5k=b['success'],current_20k=a['success'],
            parent_steps=c['steps'],prior_5k_steps=b['steps'],current_20k_steps=a['steps'],termination=a['termination_reason'],
            parent_video=c['video'],prior_5k_video=b['video'],current_20k_video=a['video']))
    for group in GROUPS:
        for arm,rs in groups.items():
            selected=[r for r in rs.values() if r['category']==group or (group=='OOD' and r['suite']=='plus')]
            counts.append(dict(group=group,arm=arm,success=sum(r['success'] for r in selected),trials=len(selected)))
            for task in range(10):
                sub=[r for r in selected if r['task_index']==task]
                taskrows.append(dict(group=group,arm=arm,task=task,success=sum(r['success'] for r in sub),trials=len(sub)))
    oldseq=[r['reference']['key'] for r in oldtrain['schedule']]; newseq=[r['reference']['key'] for r in train['schedule']]
    coverage=dict(old_updates=len(oldseq),old_unique=len(set(oldseq)),new_updates=len(newseq),new_unique=len(set(newseq)),
                  same_window_same_first_5000_update=sum(a==b for a,b in zip(oldseq,newseq[:len(oldseq)],strict=True)),
                  shared_unique_first_5000=len(set(oldseq)&set(newseq[:len(oldseq)])),shared_unique_full=len(set(oldseq)&set(newseq)))
    assert len(oldseq)==5000 and len(newseq)==20000 and coverage['new_unique']==20000
    out=HERE/('CPU_'+os.environ['SLURM_JOB_ID']);out.mkdir()
    save(out/'cases.csv',percase);save(out/'success_rates.csv',counts);save(out/'by_task.csv',taskrows)
    (out/'results.json').write_text(json.dumps(dict(contrasts=scores,coverage=coverage,source_hashes=sources,seed_count=1,exposed_development_only=True),indent=2)+'\n')
    fig,ax=plt.subplots(figsize=(9.4,4.6),layout='constrained')
    x=np.arange(5)
    for i,(key,label,color) in enumerate([('start','Common start','#67727c'),('old_5k','Earlier +5k','#7193b0'),('mean_none','Current +20k','#17566d')]):
        rows=[r for r in counts if r['arm']==key]; pct=[100*r['success']/r['trials'] for r in rows]
        b=ax.bar(x+(i-1)*.26,pct,.25,color=color,label=label);ax.bar_label(b,labels=[f"{r['success']}/{r['trials']}" for r in rows],fontsize=7,padding=2)
    ax.set_xticks(x,['Clean','All OOD','Lighting','Background','Sensor']);ax.set_ylim(0,117);ax.set_ylabel('Success rate (%)')
    ax.legend(loc='upper center',ncol=3,frameon=False);ax.spines[['right','top']].set_visible(False)
    fig.savefig(out/'success_rates.png',dpi=180);plt.close(fig)
    names=dict(start='共同起点',old_5k='原 5k 参考约束',mean_none='本轮 20k 无新增均值对齐')
    lines=['# 基线完整开发评测','','十个 LIBERO-10 任务，每个策略固定 20 个 clean 与 120 个三类视觉扰动案例。每行的策略共用相同开局和随机数规则。','','| 策略 | Clean | OOD 合计 | 光照 | 背景 | 传感器 |','|---|---:|---:|---:|---:|---:|']
    for a,name in names.items():
        rows=[r for r in counts if r['arm']==a];lines.append('| '+name+' | '+' | '.join(f"{r['success']}/{r['trials']} ({100*r['success']/r['trials']:.1f}%)" for r in rows)+' |')
    for ctrl in ('start','old_5k'):
        r=scores['OOD']['mean_none_vs_'+ctrl];lines+=['',f"20k 基线相对{names[ctrl]}在 {len(r['wins'])} 例由失败改为成功、{len(r['losses'])} 例由成功变为失败，净差 {r['net_percentage_points']:+.2f} 个百分点。按任务重采样的描述性 95% 区间为 {r['task_cluster_95pp']} 个百分点。"]
    lines+=['',f"两次参考约束续训分别从相同 v184 权重和 AdamW 开始，各自只用 clean 示范。旧 5,000 次更新覆盖 {coverage['old_unique']} 个不同窗口，本轮为 {coverage['new_unique']} 个。按示范编号和帧号核对，两个完整训练序列共有 {coverage['shared_unique_full']} 个相同窗口。训练时长与采样均不同，无法把两终点的差异仅归因于步数。这里复用旧结果，不增加独立 seed。",'','图像教师组与任务均值组待各自终点直接测试。以上是已暴露开发子集。','','[逐案例成绩与录像](cases.csv) · [配对差值及来源](results.json) · [逐任务](by_task.csv) · [成功率图](success_rates.png)']
    (out/'findings.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines[6:14]),flush=True)
if __name__=='__main__':main()
