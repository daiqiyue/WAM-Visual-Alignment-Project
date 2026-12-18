"""CPU report of a prelocked four-noise diagnostic, preserving every raw row."""
import csv
import json
import os
from pathlib import Path
import numpy as np
os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_v44_noise_plot')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v33.common import ROOT, SHARED, now, sha, write
from v34 import safe_storage

BASE = ROOT / 'alignment/v44'
HERE = BASE / 'diagnostics'


def main():
    source = HERE / 'noise_decomposition_result/summary.json'
    value = json.loads(source.read_text())
    assert value['status'] == 'completed' and value['same_noise_repeat_exact']
    assert not value['teacher_model_loaded'] and value['new_training_updates'] == value['new_policy_rollouts'] == 0
    assert len(value['rows']) == 48
    safe_storage.BASE = HERE; safe_storage.storage_check(10_000_000)
    out = SHARED / 'assets/cosmos_visual_alignment/v44_temporal_delta/noise_decomposition_v1'
    out.mkdir(parents=True, exist_ok=False)
    (BASE / 'noise_decomposition').symlink_to(out, target_is_directory=True)
    records = []
    for row in value['rows']:
        for camera, label in enumerate(['external', 'wrist']):
            item = {k: row[k] for k in ['endpoint', 'split', 'index', 'sample', 'noise_seeds']}
            item.update(camera=label)
            for field in ['MSE', 'squared_bias', 'noise_variance', 'prediction_RMS', 'zero_change_MSE']:
                item[field] = row['per_camera_' + field][camera]
            assert abs(item['MSE'] - item['squared_bias'] - item['noise_variance']) < 1e-4
            records.append(item)
    with (out / 'per_window_camera.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    text = ['# 未来变化量预测：固定四噪声误差分解', '',
        '0步与4,096步，固定4训练窗口、20独立验证窗口，每窗4个预先固定噪声。没有训练、闭环rollout或在线教师编码。四噪声不是四个独立示范；bias/variance为这四个样本的有限分解，不是总体无偏估计。', '',
        '| split | updates | camera | MSE | squared bias | noise variance | prediction RMS / target RMS |',
        '|---|---:|---|---:|---:|---:|---:|']
    for ax, split in zip(axes, ['train', 'validation']):
        selected = [x for x in value['aggregate'] if x['split'] == split]
        assert [x['endpoint'] for x in selected] == [0, 4096]
        bias, variance, labels = [], [], []
        for row in selected:
            for camera, label in enumerate(['external', 'wrist']):
                m = row['metrics']
                bias.append(m['per_camera_squared_bias'][camera]); variance.append(m['per_camera_noise_variance'][camera])
                labels.append(f"{row['endpoint']}\n{label}")
                text.append(f"|{split}|{row['endpoint']}|{label}|{m['per_camera_MSE'][camera]:.6f}|{bias[-1]:.6f}|{variance[-1]:.6f}|{m['per_camera_prediction_RMS'][camera]:.6f}|")
        x = np.arange(4)
        ax.bar(x, bias, label='Finite-noise squared bias', color='#64748b')
        ax.bar(x, variance, bottom=bias, label='Finite-noise variance', color='#60a5fa')
        ax.axhline(1, color='#d97706', linestyle='--', lw=1, label='Zero-change MSE')
        ax.set(xticks=x, xticklabels=labels, ylabel='Normalized temporal-difference error', title=split + (' / 4 windows' if split == 'train' else ' / 20 windows'))
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend(fontsize=7)
    fig.suptitle('Clean-only Theia temporal readout: four fixed noises / window')
    for ext in ['png', 'pdf']:
        fig.savefig(out / ('decomposition.' + ext), dpi=160)
    plt.close(fig)
    text += ['', '这些结果仅定位读出误差的组成。初始模型含随机projector，初始噪声误差下降不是额外未来动力学学会的证据；4k仍需与零变化及训练均值参照一起解释。不得将噪声方差直接当OOD失败根因或控制收益。原4k未过null门槛、主训练不准入的决定保留。', '',
        '[图](noise_decomposition/decomposition.png) · [全部窗口/视角CSV](noise_decomposition/per_window_camera.csv) · [原始结果](diagnostics/noise_decomposition_result/summary.json)', '']
    (BASE / 'noise_decomposition_findings.md').write_text('\n'.join(text))
    write(out / 'completed.json', dict(status='completed_requires_agent_review', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
        source_sha256=sha(source), new_training_updates=0, new_policy_rollouts=0, no_automatic_training=True))


if __name__ == '__main__':
    main()
