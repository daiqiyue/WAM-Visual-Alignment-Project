"""CPU analysis of completed training; no model forwards or parameter edits."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'alignment/policy_reference_alignment'
HERE = Path(__file__).resolve().parent
ARMS = ('reference_control', 'reference_and_KV')
BINS = ((1, 16), (17, 1000), (1001, 2500), (2501, 5000))


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    stamp = datetime.now(timezone.utc)
    out = HERE / ('CPU_' + stamp.strftime('%Y%m%dT%H%M%SZ'))
    out.mkdir()
    (out / 'source_at_execution.py').write_bytes(Path(__file__).read_bytes())
    source = BASE / 'training_report/CPU_7291472/raw_first5000_training.csv'
    config_path = BASE / 'CONFIG_LOCK.json'
    config = read(config_path)
    assert config['new_retained_updates_per_condition'] == 5000
    rows = list(csv.DictReader(source.open()))
    assert len(rows) == 10000
    q = read(BASE / 'qualification_verified.json')
    sources = {str(source): sha(source), str(config_path): sha(config_path),
               str(BASE / 'core.py'): sha(BASE / 'core.py'),
               str(BASE / 'objective.py'): sha(BASE / 'objective.py')}
    results = []
    all_arrays = {}
    for arm in ARMS:
        audit_path = BASE / (arm + '_training_verified.json')
        audit = read(audit_path)
        assert audit['completed'] and audit['full5000_schedule_exact']
        sources[str(audit_path)] = sha(audit_path)
        raw = []
        for name in (q['results'][arm]['updates_path'], audit['result']['updates_path']):
            raw.extend(json.loads(line) for line in Path(name).read_text().splitlines())
            sources[name] = sha(name)
        assert [r['step'] for r in raw] == list(range(10001, 15001))
        copied = [r for r in rows if r['arm'] == arm]
        for saved, actual in zip(copied, raw, strict=True):
            assert int(saved['new_updates']) == actual['step'] - 10000
            assert saved['key'] == actual['key']
            for field, key in [('action_fm', 'action'), ('video_fm', 'video'),
                               ('reference_MSE', 'reference_loss'), ('KV_KL', 'auxiliary'),
                               ('gradient_norm', 'gradient_norm')]:
                assert (float(saved[field]) if saved[field] else None) == actual[key]
        alpha = config['conditions'][arm]['KV_alignment_weight']
        beta = config['conditions'][arm]['C0_velocity_reference_weight']
        action = np.array([r['action'] for r in raw])
        anchor = np.array([r['reference_loss'] for r in raw])
        video = np.array([r['video'] if r['video'] is not None else 0 for r in raw])
        aux = np.array([r['auxiliary'] if r['auxiliary'] is not None else 0 for r in raw])
        norm = np.array([r['gradient_norm'] for r in raw])
        total = action + video + beta * anchor + alpha * aux
        assert all(np.isfinite(v).all() for v in (action, anchor, video, aux, norm))
        assert np.all(total > 0) and np.all(anchor >= 0)
        all_arrays[arm] = dict(anchor=anchor, total=total)
        for lo, hi in BINS:
            window = slice(lo - 1, hi)
            results.append(dict(arm=arm, first_update=lo, last_update=hi, updates=hi-lo+1,
                action_FM_mean=float(action[window].mean()),
                video_FM_mean_including_skipped_zero=float(video[window].mean()),
                reference_MSE_mean=float(anchor[window].mean()),
                reference_velocity_RMS_mean=float(np.sqrt(anchor[window]).mean()),
                reference_scalar_loss_share_median=float(np.median(beta*anchor[window]/total[window])),
                weighted_KV_scalar_loss_mean=float((alpha*aux[window]).mean()),
                preclip_gradient_norm_median=float(np.median(norm[window])),
                gradient_norm_exceeds_clip_count=int((norm[window]>1).sum())))
    with (out / 'all_fixed_bins.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0])); writer.writeheader(); writer.writerows(results)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    colors = ('#557A95', '#269A8C')
    for arm, color in zip(ARMS, colors):
        xs = np.arange(1, 5001)
        anchor = all_arrays[arm]['anchor']
        share = anchor / all_arrays[arm]['total'] * 100
        for ax, values in zip(axes, (anchor, share)):
            ax.plot(xs, values, color=color, alpha=.18, linewidth=.4)
            ax.plot(xs[99:], np.convolve(values, np.ones(100)/100, mode='valid'),
                    color=color, linewidth=1.2, label=arm)
    axes[0].set_ylabel('Valid-coordinate flow velocity MSE')
    axes[1].set_ylabel('Reference share of scalar loss (%)')
    for ax in axes:
        ax.set_xlabel('New optimizer updates')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle('Fixed reference objective: raw updates and 100-point means', fontsize=11)
    fig.tight_layout(); fig.savefig(out/'reference_objective.png', dpi=180)
    fig.savefig(out/'reference_objective.svg'); plt.close(fig)
    summary = dict(status='completed_CPU_readback', utc=stamp.isoformat(),
        retained_updates_read=10000, raw_JSON_and_CSV_exact=True,
        new_optimizer_updates=0, GPU_calls=0, new_rollouts=0, Shared_writes=0,
        sources=sources, fixed_bins=list(BINS), results=results,
        scalar_loss_scope='Actual action + valid-future video backward + beta1 reference + alpha0/.01 auxiliary. Invalid-future video contributes zero to this arithmetic sum.',
        limitations='Scalar energy shares are not gradient or AdamW update shares. Velocity errors use noised demonstration actions and valid training coordinates; they are not measured executed-action drift or OOD success. Validation reference MSE was not logged and is unavailable.')
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    lines = ['# 固定参考约束：实际训练量级', '',
        '本次只读全部已完成日志，逐值核对原始JSON与10000行CSV，没有模型前向、训练、rollout或Shared写入。', '',
        'reference监督的是同样噪声动作/时间下、有效坐标上的flow velocity；系数1并不等于硬性保持整条闭环动作。', '',
        '| 设置 | 新更新区间 | 动作FM均值 | reference MSE均值 | reference占标量总loss的中位数 | clip前norm>1次数 |',
        '|---|---|---:|---:|---:|---:|']
    for r in results:
        lines.append(f"|{r['arm']}|{r['first_update']}–{r['last_update']}|{r['action_FM_mean']:.7g}|{r['reference_MSE_mean']:.7g}|{100*r['reference_scalar_loss_share_median']:.4f}%|{r['gradient_norm_exceeds_clip_count']}/{r['updates']}|")
    lines += ['', '表中只是实际标量量级，不能由此推出哪一个梯度或AdamW参数更新占主导。完整video/KV量级和参考velocity RMS见CSV。', '',
        '验证时reference MSE未测量，保持unavailable；没有将训练参考误差当作持出集约束质量。即使训练reference较小，也不能证明闭环动作或OOD行为被保持。当前完整配对评测继续，不据本读出修改参考系数、对齐权重、终点或案例。']
    (out/'findings.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(out=str(out), results=results), ensure_ascii=False))


if __name__ == '__main__':
    main()
