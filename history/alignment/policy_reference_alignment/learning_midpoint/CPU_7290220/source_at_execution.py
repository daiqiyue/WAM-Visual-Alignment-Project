"""CPU-only complete, fixed midpoint readback; never selects a checkpoint."""
import csv
import json
import os
from pathlib import Path
from datetime import datetime, timezone
from policy_reference_alignment.common import BASE, ARMS, read, write, sha

HERE = Path(__file__).resolve().parent
JOBS = dict(zip(ARMS, ('7287300', '7287301')))
STEPS = (10000, 10016, 11000, 12500)


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    out = HERE / ('CPU_' + os.environ['SLURM_JOB_ID'])
    out.mkdir()
    (out / 'inputs').mkdir()
    (out / 'source_at_execution.py').write_bytes(Path(__file__).read_bytes())
    qualification = read(BASE / 'qualification_verified.json')
    points, training, provenance = [], [], {}
    for arm, job in JOBS.items():
        directory = BASE / 'training' / arm / f'GPU_{job}_attempt_0'
        rows = []
        for index, (source, limit) in enumerate([
            (Path(qualification['results'][arm]['updates_path']), 16),
            (directory / 'updates.jsonl', 2484),
        ]):
            raw = source.read_bytes().rpartition(b'\n')[0]
            part = [json.loads(line) for line in raw.splitlines() if line][:limit]
            assert len(part) == limit
            rows.extend(part)
            snapshot = out / 'inputs' / f'{arm}_{index}_updates.jsonl'
            snapshot.write_text(''.join(json.dumps(row) + '\n' for row in part))
            provenance[str(snapshot)] = sha(snapshot)
        assert [row['step'] for row in rows] == list(range(10001, 12501))
        plan = read(BASE / 'training_plans' / f'{arm}.json')
        assert all(row['key'] == spec['reference']['key'] and spec['window']['split'] == 'train'
                   for row, spec in zip(rows, plan['schedule'][:2500], strict=True))
        for row in rows:
            training.append(dict(arm=arm, new_updates=row['step']-10000,
                key=row['key'], action_fm=row['action'], video_fm=row['video'],
                reference_mse=row['reference_loss'], KV_KL=row['auxiliary']))
        for step in STEPS:
            source = directory / f'validation_{step}.json'
            value = read(source)
            assert len(value['windows']) == 142 and value['episodes'] == 71 and value['auxiliary_windows'] == 20
            snapshot = out / 'inputs' / f'{arm}_validation_{step}.json'
            snapshot.write_bytes(source.read_bytes())
            provenance[str(snapshot)] = sha(snapshot)
            points.append(dict(arm=arm, new_updates=step-10000,
                action_fm=value['action_fm'], normalized_continuous_action_MAE=value['action_mae'],
                KV_KL=value['auxiliary'], video_validation_loss='unavailable',
                reference_validation_loss='unavailable', source=str(source), sha256=sha(source)))
    for name, rows in [('raw_first2500_training.csv', training), ('validation_points.csv', points)]:
        with (out/name).open('x', newline='') as handle:
            writer=csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = ['Reference control', 'Reference + V-JEPA2 K/V']
    colors = ['#4C88B5', '#269A8C']
    fig, axes = plt.subplots(1,3,figsize=(12,3.5))
    for ax, field, title in zip(axes, ['action_fm','normalized_continuous_action_MAE','KV_KL'],
            ['Validation action loss', 'Validation continuous action MAE', 'Validation K/V alignment KL']):
        for arm, label, color in zip(ARMS, labels, colors):
            rows = [r for r in points if r['arm']==arm]
            ax.plot([r['new_updates'] for r in rows], [r[field] for r in rows], 'o-', label=label, color=color)
        ax.set_title(title,fontsize=10); ax.set_xlabel('New optimizer updates')
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False,fontsize=8)
    fig.tight_layout();fig.savefig(out/'validation_losses.png',dpi=180);fig.savefig(out/'validation_losses.svg');plt.close(fig)
    fig, axes = plt.subplots(2,2,figsize=(11,6))
    for ax, field, title in zip(axes.flat,['action_fm','video_fm','reference_mse','KV_KL'],
            ['Action FM', 'Video FM', 'Fixed-policy reference MSE', 'K/V alignment KL']):
        for arm, label, color in zip(ARMS, labels, colors):
            rows=[r for r in training if r['arm']==arm and r[field] is not None]
            if not rows: continue
            x=np.array([r['new_updates'] for r in rows]); y=np.array([r[field] for r in rows])
            ax.plot(x,y,color=color,alpha=.16,lw=.4)
            ax.plot(x[99:],np.convolve(y,np.ones(100)/100,mode='valid'),color=color,lw=1.3,label=label)
        ax.set_title(title);ax.set_xlabel('New optimizer updates');ax.spines[['top','right']].set_visible(False)
    axes.flat[0].legend(frameon=False,fontsize=8)
    fig.tight_layout();fig.savefig(out/'training_losses.png',dpi=180);fig.savefig(out/'training_losses.svg');plt.close(fig)
    last={r['arm']:r for r in points if r['new_updates']==2500}
    relative={k:100*(last[ARMS[1]][k]/last[ARMS[0]][k]-1) for k in ['action_fm','normalized_continuous_action_MAE','KV_KL']}
    summary=dict(status='completed', utc=datetime.now(timezone.utc).isoformat(),CPU_job=os.environ['SLURM_JOB_ID'],
        fixed_steps=list(STEPS),validation=points,aligned_relative_to_control_percent=relative,
        training_rows=len(training), sources=provenance, script_sha256=sha(__file__),
        GPU_calls=0,new_training_updates=0,new_rollouts=0,Shared_writes=0)
    write(out/'summary.json',summary)
    lines=['# 固定2500步中点学习曲线','',
      '完整纳入两组各2500条真实更新及所有0/16/1000/2500步验证点，不选择checkpoint。原始点保留，100点均值仅辅助展示。',
      '', '| 设置 | 新更新 | 动作FM | 归一化连续动作MAE | 验证K/V KL |','|---|---:|---:|---:|---:|']
    for p in points:
        lines.append(f"| {p['arm']} | {p['new_updates']} | {p['action_fm']:.9g} | {p['normalized_continuous_action_MAE']:.9g} | {p['KV_KL']:.9g} |")
    lines += ['', f'2500步对齐组相对匹配对照变化（百分比）：`{json.dumps(relative)}`。',
      '动作验证为独立142窗口/71 episodes；K/V为其中预锁20窗口/10 episodes。没有验证video/reference损失，保持unavailable。',
      '当前K/V目标在验证集改善，但动作误差并未同步改善；不足以证明OOD控制净收益或训练平台期。',
      '保持已锁5000步终点和每组20 clean+120旧Plus视觉开发评测，不根据此中点改变配置或新增训练。',
      '共同初始化包含既有clean腕部定位训练，784-token接口和现有动作专家保留；不是原始发布C0或从头训练的动作头。']
    (out/'findings.md').write_text('\n'.join(lines)+'\n')
    write(HERE/'LATEST.json',dict(status='completed',CPU_job=os.environ['SLURM_JOB_ID'],report=str(out/'findings.md'),summary=str(out/'summary.json'),sha256=sha(out/'summary.json')))
    print('MIDPOINT_READBACK_COMPLETE',out,flush=True)


if __name__ == '__main__':main()
