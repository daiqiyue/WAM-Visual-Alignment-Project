"""Read the fixed 15k baseline validation before the 16k recovery boundary."""
import csv
from collections import Counter,defaultdict
import hashlib
import json
import os
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent/'teacher_mean_alignment'
ARMS={'mean_none':'No new alignment','mean_task':'Task-mean control','mean_teacher':'V-JEPA2 mean'}
OFFSETS=(0,16,1000,2000,5000,10000,15000)


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path,rows):
    with path.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows=[];identity=None;baseline={}
    split_path=STUDY/'calibration_plan.json'
    sources={str(split_path):sha(split_path),str(Path(__file__).resolve()):sha(Path(__file__))}
    split=load(split_path)['feature_specs']
    task={spec['spec']['episode_index']:spec['spec']['task_index'] for spec in split if spec['spec']['split']=='validation'}
    for arm in ARMS:
        p=STUDY/'training_plans'/f'{arm}.json'; plan_hash=sha(p)
        sources[str(p)]=plan_hash
        folder=STUDY/'training'/arm
        limit=15000 if arm=='mean_none' else 5000
        for n in [k for k in OFFSETS if k<=limit]:
            [f]=list(folder.glob(f'GPU_*/validation_{10000+n}.json'))
            assert sha(f.with_name('plan_at_execution.json'))==plan_hash
            v=load(f);sources[str(f)]=sha(f)
            ids=[(r['index'],r['episode'],r['key']) for r in v['windows']]
            if identity is None:identity=ids
            assert ids==identity and len(set(ids))==len(ids)==142 and v['episodes']==71
            assert set(Counter(r[1] for r in ids).values())=={2}
            assert mean(w['action_fm'] for w in v['windows'])==v['action_fm'] and mean(w['mae'] for w in v['windows'])==v['action_mae']
            if arm=='mean_none':
                baseline[n]=v['windows']
            rows.append(dict(arm=arm,new_updates=n,action_FM=v['action_fm'],normalized_action_MAE=v['action_mae'],
                external_teacher_MSE=v['teacher_mean_MSE'][0],wrist_teacher_MSE=v['teacher_mean_MSE'][1]))
    current=[f for f in sources if f.endswith('validation_25000.json')]
    assert len(current)==1
    f=Path(current[0]);trace=f.with_name('updates.jsonl')
    reached=False
    with trace.open() as stream:
        for line in stream:
            r=json.loads(line)
            if r['step']==25000:
                assert r['key']==load(STUDY/'training_plans/mean_none.json')['schedule'][14999]['reference']['key']
                reached=True
                break
    assert reached
    deltas=defaultdict(list)
    for old,new in zip(baseline[10000],baseline[15000],strict=True):
        assert old['key']==new['key']
        deltas[new['episode']].append((new['mae']-old['mae'],new['action_fm']-old['action_fm']))
    paired=[dict(episode=k,task=task[k],mae_change=mean(d[0] for d in v),
                 action_FM_change=mean(d[1] for d in v)) for k,v in sorted(deltas.items())]
    out=HERE/('validation_15000_CPU_'+os.environ['SLURM_JOB_ID']);out.mkdir()
    write_csv(out/'all_measured.csv',rows);write_csv(out/'baseline_paired_episodes.csv',paired)
    fig,axes=plt.subplots(1,2,figsize=(9.6,3.6),layout='constrained')
    for ax,key,label in zip(axes,('action_FM','normalized_action_MAE'),('Action flow-matching loss','Normalized action MAE')):
        for (arm,name),marker,style in zip(ARMS.items(),('o','x','+'),('-','--',':')):
            group=[r for r in rows if r['arm']==arm]
            ax.plot([r['new_updates'] for r in group],[r[key] for r in group],linestyle=style,marker=marker,label=name)
        ax.set(xlabel='New optimizer updates',ylabel=label);ax.grid(alpha=.2)
        ax.ticklabel_format(axis='y',style='plain',useOffset=False)
    axes[0].legend(fontsize=8,frameon=False)
    fig.suptitle('Clean LIBERO-10 validation · 142 windows from 71 episodes')
    fig.savefig(out/'validation.png',dpi=180);plt.close(fig)
    lower=sum(r['mae_change']<0 for r in paired)
    summary=dict(source_hashes=sources,shared_comparison_through=5000,baseline_validation_through=15000,
        baseline_episodes_with_lower_MAE_vs_10000=lower,episodes=71,new_rollouts=0,
        checkpoint_at_15000=False,final_checkpoint_selection='fixed 20000 updates')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    main_rows=[r for r in rows if r['arm']=='mean_none' and r['new_updates'] in (0,5000,10000,15000)]
    lines=['# 无新增均值对齐基线的 clean 验证','',
           '同一批 71 条独立验证示范，每条使用两个固定窗口。MAE 是动作块六个连续控制维度上的归一化绝对误差。','',
           '| 新增更新 | 动作流匹配损失 | 动作 MAE |','|---:|---:|---:|']
    lines.extend(f"| {r['new_updates']:,} | {r['action_FM']:.8f} | {r['normalized_action_MAE']:.8f} |" for r in main_rows)
    lines.extend(['',f'从 10,000 到 15,000 步，{lower}/71 条验证示范的平均动作 MAE 下降。这是预先安排的中间验证点。15,000 步没有单独保存权重。三组的闭环比较使用各自预定的 20,000 步终点。','',
                  '[实测曲线](validation.png) · [全部数值](all_measured.csv) · [逐示范变化](baseline_paired_episodes.csv)'])
    (out/'findings.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(latest=main_rows[-1],episodes_with_lower_MAE=lower)),flush=True)


if __name__=='__main__':
    main()
