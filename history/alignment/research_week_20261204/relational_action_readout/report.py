"""Summarize a completed locked head intervention at episode and task level."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

def report(directory):
    receipt = json.loads((directory / 'completed.json').read_text())
    source = directory / 'windows.csv'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == receipt['results_sha256']
    assert receipt['sham_exact'] == receipt['windows'] == 71 and receipt['policy_updates'] == 0
    with source.open() as handle:
        rows = list(csv.DictReader(handle))
    labels = {'native': '原生', 'bounded_teacher': '加入动作距离的教师', 'raw_teacher': '原始教师距离',
              'shuffled_anchor': '打乱对应关系'}
    data = defaultdict(dict)
    tasks = {}
    for r in rows:
        episode, task = int(r['episode']), int(r['task'])
        assert r['condition'] in labels and episode not in data[r['condition']]
        assert tasks.setdefault(episode, task) == task
        data[r['condition']][episode] = r
    assert len(rows) == 284 and all(set(group) == set(tasks) for group in data.values())
    assert set(tasks.values()) == set(range(10))
    episodes = sorted(tasks)
    def values(name, key):
        return np.array([float(data[name][i][key]) for i in episodes])
    preview = ['# 当前视觉表示变化对原生动作头的影响', '',
        '共同 v184 策略在 71 条独立 clean 验证示范上各执行一个八步动作块。原值回填在全部 71 个窗口逐值复现原动作。表中动作误差是前六维控制命令的绝对误差，平移和旋转采用数据集各自的命令单位；夹爪按原始 0/1 命令计分。', '',
        '| 干预 | 六维 MAE | 平移 MAE | 旋转 MAE | 夹爪错误 / 568 | 相对原生六维动作改变量 |',
        '|---|---:|---:|---:|---:|---:|']
    for name, label in labels.items():
        scores = [values(name,k).mean() for k in ('MAE','translation','rotation')]
        assert np.isclose(scores[0], receipt['metrics'][name]['MAE'])
        preview.append(f"| {label} | {scores[0]:.7f} | {scores[1]:.7f} | {scores[2]:.7f} | {int(values(name,'grip_wrong').sum())} | {values(name,'action_change').mean():.7f} |")
    preview += ['', '按示范配对比较加入动作距离的教师。负的 MAE 差值表示更接近专家动作。括号内为固定 seed 7 对十个任务等权重采样 10,000 次得到的描述性区间。', '',
        '| 比较对象 | 71 窗平均差 | 改善 / 相同 / 退化 | 任务等权差及区间 |','|---|---:|---:|---:|']
    bytask = []
    taskids = np.array([tasks[i] for i in episodes])
    blocks = np.random.default_rng(7).integers(10,size=(10000,10))
    for name in ('native', 'raw_teacher', 'shuffled_anchor'):
        diff = values('bounded_teacher','MAE') - values(name,'MAE')
        means = np.array([diff[taskids == t].mean() for t in range(10)])
        bytask.extend(dict(task=t,reference=name,episodes=int(sum(taskids==t)),MAE_difference=x) for t,x in enumerate(means))
        low,high = np.quantile(means[blocks].mean(axis=1),[.025,.975])
        preview.append(f"| {labels[name]} | {diff.mean():+.7f} | {(diff<0).sum()} / {(diff==0).sum()} / {(diff>0).sum()} | {means.mean():+.7f} ({low:+.7f}, {high:+.7f}) |")
    gate = values('bounded_teacher','MAE').mean() < min(values(m,'MAE').mean() for m in ('native','shuffled_anchor'))
    assert bool(gate) == receipt['passes']
    statement = '有界教师同时优于原生和错配对照，达到此项 clean 离线筛查的预定条件。' if gate else '有界教师未能同时优于原生和错配对照，未达到本项预定条件。'
    preview += ['', statement+' 本试验不更新策略，没有新增闭环或 OOD 成功率。',
                '', '[逐示范数据](windows.csv) · [逐任务差值](tasks.csv) · [模型运行凭据](completed.json) · [测量约定](../plan.md)']
    with (directory/'tasks.csv').open('w') as handle:
        writer = csv.DictWriter(handle,fieldnames=bytask[0].keys())
        writer.writeheader()
        writer.writerows(bytask)
    (directory/'findings.md').write_text('\n'.join(preview)+'\n')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    report(parser.parse_args().directory)
