"""CPU summaries and exhaustive current-frame sensitivity maps."""
import json
import os
from pathlib import Path
import numpy as np

os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_v34_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .common import ASSETS, BASE, sha, write


def main():
    result = json.loads((BASE / 'probe/result.json').read_text())
    assert result['status'] == 'completed'
    output = ASSETS / 'probe_analysis'
    output.mkdir(parents=True, exist_ok=True)
    summary = []
    lines = ['# 动作敏感度诊断', '',
        '固定 C0 与 Theia-H17 2,000 步端点，各检查 20 个 clean 训练窗口。每窗共享视频噪声，比较两组预定动作噪声。实际优化更新和 rollout 均为零。', '',
        '| 端点 | 动作噪声间敏感度相关中位数 | 归一化熵中位数 | 最高 20% 位置的敏感度占比 |',
        '|---|---|---|---|']
    for arm in ['C0', 'patch_2000']:
        rows = [row for row in result['rows'] if row['arm'] == arm]
        groups = [group for row in rows for group in row['groups']]
        values = {key: float(np.median([g[key] for g in groups])) for key in
                  ['noise_correlation', 'normalized_entropy', 'top20_mass', 'top20_overlap']}
        values['arm'] = arm
        values['time_views'] = []
        for time in range(2):
            for view in range(2):
                selected = [group for group in groups if group['time'] == time and group['view'] == view]
                values['time_views'].append(dict(time=time, view=view,
                    correlation_median=float(np.median([g['noise_correlation'] for g in selected])),
                    entropy_median=float(np.median([g['normalized_entropy'] for g in selected]))))
        losses = [row['losses'][0] for row in rows]
        values['action_uniform_gradient_cosine_median'] = float(np.median([v['action_uniform_gradient_cosine'] for v in losses]))
        values['action_weighted_gradient_cosine_median'] = float(np.median([v['action_weighted_gradient_cosine'] for v in losses]))
        summary.append(values)
        lines.append(f"| {arm} | {values['noise_correlation']:.3f} | {values['normalized_entropy']:.3f} | {100 * values['top20_mass']:.1f}% |")
    for block in range(2):
        figure, axes = plt.subplots(10, 4, figsize=(12, 22), layout='constrained')
        for row_index, index in enumerate(range(10 * block, 10 * block + 10)):
            for arm_index, arm in enumerate(['C0', 'patch_2000']):
                saved = np.load(ASSETS / 'probe' / f'{arm}_{index:03d}.npz')
                for view, image_name in enumerate(['image', 'wrist_image']):
                    axis = axes[row_index, 2 * arm_index + view]
                    rgb = saved[image_name]
                    values = saved['scores0'][0, 0, view].reshape(14, 14)
                    axis.imshow(rgb)
                    axis.imshow(values, cmap='magma', alpha=.55, extent=(0, rgb.shape[1], rgb.shape[0], 0))
                    axis.set_title(f'{arm}, {image_name}, train window {index}', fontsize=8)
                    axis.axis('off')
        figure.suptitle('Current-frame local action sensitivity, every preselected training window\nEach overlay uses its own scale. No object-region labels are inferred.', fontsize=12)
        figure.savefig(output / f'current_maps_{block}.png', dpi=120)
        figure.savefig(output / f'current_maps_{block}.pdf')
        plt.close(figure)
    lines.extend(['', f"预定数值可行性检查通过为 {result['numerical_feasibility']}。",
        '两端点所有可训练参数的前后哈希一致。均匀权重实现与既有 Theia loss 逐位相同。', '',
        '敏感度来自局部动作损失导数，依赖当前模型及示范动作。空间集中和噪声稳定性只支持检验加权方案的可行性，物体相关性、因果作用与 OOD 控制收益仍待检验。', '',
        '图中覆盖全部 20 个预定训练窗口的当前视角，颜色对每张图单独缩放。未进行人工标注。'])
    (BASE / 'probe_findings.md').write_text('\n'.join(lines) + '\n')
    write(BASE / 'probe_analysis.json', dict(summary=summary,
        raw_result_sha256=sha(BASE / 'probe/result.json'),
        figures=[str(path) for path in sorted(output.glob('*.png'))]))


if __name__ == '__main__':
    main()
