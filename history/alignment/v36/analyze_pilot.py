"""Plot observed pilot losses only; never infer closed-loop success from them."""
import json
import os
from pathlib import Path

import numpy as np
os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_v36_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from v33.common import ROOT, SHARED, now, sha, write
from v34 import safe_storage

BASE = ROOT / 'alignment/v36'


def main():
    safe_storage.BASE = BASE
    safe_storage.storage_check(10_000_000)
    output = SHARED / 'assets/cosmos_visual_alignment/v36_current_semantic_readout/learning_progress'
    output.mkdir(parents=True, exist_ok=True)
    alias = BASE / 'learning_progress'
    if not alias.exists():
        alias.symlink_to(output, target_is_directory=True)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    results, hashes, validation_keys = {}, {}, None
    for source, label, color in [('online_current', 'Online frozen Theia', '#ea580c'),
                                 ('distilled_current', 'Distilled current features', '#0891b2')]:
        out = BASE / 'outputs' / f'{source}_pilot5000_attempt0/warm_theia/seed0'
        path = out / 'updates.jsonl'
        train = [json.loads(line) for line in path.read_bytes().rpartition(b'\n')[0].splitlines()] if path.exists() else []
        assert [r['step'] for r in train] == list(range(1, len(train) + 1))
        validation = {}
        for path in sorted(out.glob('validation_*.json')):
            value = json.loads(path.read_text())
            assert value['windows'] == 142 and value['episodes'] == 71
            keys = [(r['task_index'], r['sample']) for r in value['samples']]
            if validation_keys is None:
                validation_keys = keys
            assert keys == validation_keys
            validation[int(path.stem.split('_')[-1])] = {k: v for k, v in value.items() if k != 'samples'}
            hashes[str(path)] = sha(path)
        for axis, field in zip(axes, ['action_loss', 'alignment_loss']):
            if train:
                x, y = np.array([r['step'] for r in train]), np.array([r[field] for r in train])
                axis.plot(x, y, color=color, alpha=.12, linewidth=.4)
                if len(y) >= 100:
                    axis.plot(x[99:], np.convolve(y, np.ones(100) / 100, 'valid'), color=color,
                              linewidth=1, label=label + ' train100')
            points = [(step, v['mean_' + field]) for step, v in sorted(validation.items())]
            if points:
                axis.plot(*np.array(points).T, 'o--', color=color, markersize=4,
                          linewidth=1.3, label=label + ' validation')
        results[source] = dict(actual_updates=len(train), distinct_episodes=len({r['episode_index'] for r in train}),
            distinct_windows=len({r['sample'] for r in train}), validation=validation,
            training_source=str(out / 'updates.jsonl'))
    for axis, title in zip(axes, ['Action flow-matching loss', 'Theia cosine loss']):
        axis.set(title=title, xlabel='Optimizer updates', ylabel='Loss')
        axis.spines[['top', 'right']].set_visible(False)
        if axis.lines:
            axis.legend(fontsize=7)
    axes[0].set_yscale('log')
    figure.suptitle('Clean LIBERO-10 pilot · fixed 71-episode /142-window validation')
    for suffix in ['png', 'pdf']:
        figure.savefig(output / ('curves.' + suffix), dpi=160)
    plt.close(figure)
    report = dict(utc=now(), status='completed CPU analysis', actual=results,
        validation_sources=hashes, script_sha256=sha(__file__), new_rollouts=0,
        closedloop_success='not measured', smoothing='100-update mean; raw points retained')
    write(output / 'summary.json', report)
    lines = ['# 当前语义读取的真实学习进展', '', f'更新时间：{report["utc"]}。', '',
        '原始训练点保留，100步均值仅辅助阅读。验证点来自固定71个保留episodes、142个窗口；未测点保持缺失。', '',
        '| 设置 | 实际更新 | 训练episodes | 不同训练窗口 | 最近动作验证loss |', '|---|---|---|---|---|']
    for source, value in results.items():
        latest = value['validation'][max(value['validation'])]['mean_action_loss'] if value['validation'] else None
        metric = f'{latest:.6f}' if latest is not None else 'unavailable'
        lines.append(f'| {source} | {value["actual_updates"]} | {value["distinct_episodes"]} | {value["distinct_windows"]} | {metric} |')
    lines += ['', '此处是拟合和数据覆盖，不是闭环成功率。新LIBERO-Plus控制收益尚未评测。', '',
              '[曲线](learning_progress/curves.png) · [原始来源](learning_progress/summary.json)', '']
    (BASE / 'learning_progress.md').write_text('\n'.join(lines))
    print(json.dumps(dict(actual_updates={k: v['actual_updates'] for k, v in results.items()})), flush=True)


if __name__ == '__main__':
    main()
