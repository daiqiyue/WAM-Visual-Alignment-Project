"""Compare all saved full-clean validation readouts; no model execution."""
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
import numpy as np
from v33.common import ROOT, sha, digest, write, now

BASE=Path(__file__).resolve().parent


def save_csv(name,rows):
    with (BASE/name).open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    p=json.loads((BASE/'plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for path,h in p['sources'].items():assert sha(ROOT/path)==h,path
    raw=[];input_hashes={}
    for entry in p['validation_files']:
        file=Path(entry['path']);input_hashes[str(file)]=sha(file)
        assert input_hashes[str(file)]==entry['sha256']
        data=json.loads(file.read_text());assert data['windows']==142 and data['episodes']==71
        for window in data['samples']:
            episode=window['sample'].split(':')[0]
            for horizon in ('near','far'):
                values=window['common_true_future_metrics'][horizon]
                if values is None:continue
                for camera in ('external','wrist'):
                    metrics=values[camera]
                    assert metrics['repeat_true_current_MSE']==metrics['zero_delta_MSE']
                    raw.append(dict(arm=entry['arm'],step=entry['step'],index=window['index'],
                        sample=window['sample'],episode=episode,task_index=window['task_index'],
                        horizon=horizon,camera=camera,**metrics))
    teacher=defaultdict(list)
    for row in raw:
        teacher[row['index'],row['sample'],row['horizon'],row['camera']].append(row)
    maximum_teacher_difference=0.
    for key,group in teacher.items():
        assert len(group)==9 and {(r['arm'],r['step']) for r in group}=={(a,s) for a in p['arms'] for s in p['steps']}
        for metric in ('repeat_true_current_MSE','repeat_true_current_cosine','zero_delta_MSE'):
            values=np.asarray([r[metric] for r in group]);maximum_teacher_difference=max(maximum_teacher_difference,float(values.max()-values.min()))
            assert np.allclose(values,values[0],rtol=1e-6,atol=1e-7),(key,metric,values)
        initial=[r for r in group if r['step']==0]
        for metric in ('absolute_MSE','absolute_cosine','delta_head_to_true_delta_MSE','zero_state_absolute_MSE'):
            assert np.allclose([r[metric] for r in initial],initial[0][metric],rtol=1e-6,atol=1e-7)
    # Explicit keys prevent changing metric inclusion when column ordering changes.
    metrics=['absolute_MSE','absolute_cosine','repeat_true_current_MSE','repeat_true_current_cosine',
        'delta_head_to_true_delta_MSE','zero_delta_MSE','zero_state_absolute_MSE']
    aggregates=[];bytask=[]
    for arm in p['arms']:
        for step in p['steps']:
            for horizon in ('near','far'):
                for camera in ('external','wrist'):
                    rows=[r for r in raw if r['arm']==arm and r['step']==step and r['horizon']==horizon and r['camera']==camera]
                    episodes=defaultdict(list)
                    for r in rows:episodes[r['episode']].append(r)
                    mean={m:float(np.mean([r[m] for r in rows])) for m in metrics}
                    episode_mean={m:float(np.mean([np.mean([r[m] for r in group]) for group in episodes.values()])) for m in metrics}
                    aggregates.append(dict(arm=arm,step=step,horizon=horizon,camera=camera,
                        valid_windows=len(rows),valid_episodes=len(episodes),**mean,
                        absolute_MSE_over_repeat_actual_current=mean['absolute_MSE']/mean['repeat_true_current_MSE'],
                        absolute_MSE_over_zero_state=mean['absolute_MSE']/mean['zero_state_absolute_MSE'],
                        second_head_MSE_over_zero_change=mean['delta_head_to_true_delta_MSE']/mean['zero_delta_MSE'],
                        episode_balanced_absolute_MSE=episode_mean['absolute_MSE'],
                        episode_balanced_repeat_current_MSE=episode_mean['repeat_true_current_MSE'],
                        episode_balanced_absolute_cosine=episode_mean['absolute_cosine']))
                    for task in range(10):
                        group=[r for r in rows if r['task_index']==task]
                        assert group
                        bytask.append(dict(arm=arm,step=step,horizon=horizon,camera=camera,task_index=task,
                            valid_windows=len(group),**{m:float(np.mean([r[m] for r in group])) for m in metrics}))
    contrasts=[]
    for horizon in ('near','far'):
        for camera in ('external','wrist'):
            a=next(r for r in aggregates if r['arm']=='current' and r['step']==5000 and r['horizon']==horizon and r['camera']==camera)
            b=next(r for r in aggregates if r['arm']=='future' and r['step']==5000 and r['horizon']==horizon and r['camera']==camera)
            contrasts.append(dict(horizon=horizon,camera=camera,current_supervised_head_future_MSE=a['absolute_MSE'],
                future_supervised_head_future_MSE=b['absolute_MSE'],future_over_current_MSE=b['absolute_MSE']/a['absolute_MSE'],
                current_supervised_head_future_cosine=a['absolute_cosine'],future_supervised_head_future_cosine=b['absolute_cosine'],
                repeat_actual_current_teacher_MSE=b['repeat_true_current_MSE'],
                repeat_actual_current_teacher_cosine=b['repeat_true_current_cosine'],
                future_delta_MSE_over_zero_change=b['second_head_MSE_over_zero_change']))
    for name,rows in [('raw_measured_points.csv',raw),('aggregates.csv',aggregates),('per_task.csv',bytask),('future_vs_current5000.csv',contrasts)]:save_csv(name,rows)
    record=dict(status='completed_CPU_all_saved_full_validation_readout_comparison',utc=now(),CPU_job=os.environ.get('SLURM_JOB_ID'),
        plan_sha256=p['identity_sha256'],validation_source_sha256=input_hashes,raw_valid_group_camera_rows=len(raw),
        full_windows_per_file=142,independent_validation_episodes=71,maximum_teacher_reference_difference=maximum_teacher_difference,
        contrasts5000=contrasts,new_training_updates=0,new_GPU_forwards=0,new_rollouts=0,
        delta_cosine='unavailable; not reconstructed from aggregate loss',
        actual_loss='SmoothL1(beta1)+1-cosine, absolute+second target, traininglambda0.1; diagnostic MSE is not training loss',
        second_head_interpretation='future head is trained on delta; current second head on current target; none heads untrained',
        repeated_current_reference='Frozen actual current teacher uses4-frame historical clip and extra encoder cost; student sees current RGB only. Reference is diagnostic, not a matched-input/compute policy.',
        no_checkpoint_selection=True,no_control_benefit_claim=True)
    write(BASE/'completed.json',record)
    lines=['# 现有验证读出：未来监督相较当前监督的额外信息','',
        '仅CPU读取三臂全部0/1000/5000完整验证文件；每份142窗口/71独立clean验证episodes。没有补测、GPU前向、训练或新rollout。','',
        '| 未来时段/相机 | 当前监督头预测未来 MSE | 未来监督头预测未来 MSE | 后者/前者 | 未来头 cosine | 重复真实当前教师 cosine |',
        '|---|---:|---:|---:|---:|---:|']
    for r in contrasts:
        lines.append(f"|{r['horizon']}/{r['camera']}|{r['current_supervised_head_future_MSE']:.6f}|{r['future_supervised_head_future_MSE']:.6f}|{r['future_over_current_MSE']:.6f}|{r['future_supervised_head_future_cosine']:.4f}|{r['repeat_actual_current_teacher_cosine']:.4f}|")
    lines += ['', '所有原始点、窗口平均、episode平衡均值和十任务拆分均保留。上表MSE比值为均值之比；有效窗口/episode数按时段记录，未把同episode多窗口当独立示范。',
        '', '读出指标和控制收益分开。current的第二头学的是当前目标，不将其delta误差当成该方法的动态学习任务；none的辅助头未训练，其较差读出不能证明整个表示无信息。未来delta的方向cosine未单独保存，保持unavailable。',
        '', '重复真实当前教师是参考：它使用四帧历史clip及额外冻结教师；学生只有当前RGB。它不是同输入/同在线成本的控制基线，也不用于输入真实未来。训练loss为SmoothL1+cosine，不能把这里的MSE当原训练loss。',
        '', '只有三个完整验证端点，不宣布收敛，也不依据此分析自动续训或选择checkpoint。闭环净控制收益等待固定OOD完整配对。']
    (BASE/'findings.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(contrasts),flush=True)


if __name__=='__main__':main()
