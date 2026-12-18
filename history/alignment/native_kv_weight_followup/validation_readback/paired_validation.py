"""CPU-only paired analysis of existing, fixed clean validation endpoints."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parent.parent
OLD = BASE.parent / 'native_kv_alignment_followup'
INPUTS = {
    'higher': BASE / 'learning_review/CPU_7273788/validation_by_window.csv',
    'previous': OLD / 'learning_review/CPU_7262994/validation_by_window.csv',
}
METRICS = ('action_fm', 'mae', 'first_four')
CONTRASTS = (
    ('weight_01', 'weight_001'), ('weight_01', 'matched_native'),
    ('weight_01', 'common_10k'), ('weight_001', 'matched_native'),
    ('weight_001', 'common_10k'), ('matched_native', 'common_10k'),
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    assert not path.exists(), path
    path.write_text(json.dumps(data, indent=2) + '\n')


def prepare():
    write(HERE / 'plan.json', dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256=sha(__file__),
        input_sha256={str(p): sha(p) for p in INPUTS.values()},
        endpoint_steps={'common_10k': 10000, 'matched_native': 15000,
                        'weight_001': 15000, 'weight_01': 15000},
        metrics=METRICS, contrasts=CONTRASTS, windows=142, episodes=71,
        windows_per_episode=2, bootstrap_unit='episode', bootstrap_samples=10000,
        bootstrap_seed=90517, confidence_percentiles=[2.5, 97.5],
        no_new_training=True, no_new_model_or_simulator_calls=True,
        no_OOD_inputs=True, no_checkpoint_selection=True,
        scope='Descriptive paired clean validation; one training seed, fixed tasks. '
              'Episode resampling does not quantify new-task or new-training-seed uncertainty.'))


def run():
    import numpy as np
    cpu_start = time.process_time()
    plan = json.loads((HERE / 'plan.json').read_text())
    assert sha(__file__) == plan['source_sha256']
    assert all(sha(p) == s for p, s in plan['input_sha256'].items())
    raw = {}
    for name, path in INPUTS.items():
        with path.open() as stream:
            raw[name] = list(csv.DictReader(stream))
    select = lambda rows, step, arm=None: [r for r in rows
              if int(r['step']) == step and (arm is None or r['arm'] == arm)]
    arms = {
        'common_10k': select(raw['higher'], 10000),
        'weight_01': select(raw['higher'], 15000),
        'weight_001': select(raw['previous'], 15000, 'joint_current_kv'),
        'matched_native': select(raw['previous'], 15000, 'matched_native'),
    }
    previous_initial = select(raw['previous'], 10000, 'joint_current_kv')
    keys = [(r['key'], r['episode'], r['index']) for r in arms['common_10k']]
    assert len(keys) == len(set(keys)) == plan['windows']
    for rows in [*arms.values(), previous_initial]:
        assert [(r['key'], r['episode'], r['index']) for r in rows] == keys
        assert all(np.isfinite(float(r[m])) for r in rows for m in METRICS)
    for a, b in zip(arms['common_10k'], previous_initial):
        assert all(float(a[m]).hex() == float(b[m]).hex() for m in METRICS)
    episodes = sorted({r['episode'] for r in arms['common_10k']}, key=int)
    assert len(episodes) == plan['episodes']
    index = {e: [i for i, r in enumerate(arms['common_10k']) if r['episode'] == e]
             for e in episodes}
    assert all(len(ids) == plan['windows_per_episode'] for ids in index.values())
    samples = np.random.default_rng(plan['bootstrap_seed']).integers(
        0, len(episodes), size=(plan['bootstrap_samples'], len(episodes)))
    statistics, pairs = {}, []
    for candidate, control in CONTRASTS:
        name = candidate + '_minus_' + control
        statistics[name] = {}
        for metric in METRICS:
            new = np.array([float(r[metric]) for r in arms[candidate]])
            old = np.array([float(r[metric]) for r in arms[control]])
            delta = new - old
            episode_delta = np.array([delta[index[e]].mean() for e in episodes])
            ci = np.percentile(episode_delta[samples].mean(axis=1),
                               plan['confidence_percentiles'])
            statistics[name][metric] = dict(
                candidate_mean=float(new.mean()), control_mean=float(old.mean()),
                mean_difference=float(delta.mean()),
                relative_mean_difference_percent=float(100 * delta.mean() / old.mean()),
                episode_median_difference=float(np.median(episode_delta)),
                episodes_increased=int((episode_delta > 0).sum()),
                episodes_decreased=int((episode_delta < 0).sum()),
                episodes_equal=int((episode_delta == 0).sum()),
                episode_bootstrap_95_interval=[float(x) for x in ci])
            for i, (key, episode, position) in enumerate(keys):
                pairs.append(dict(contrast=name, metric=metric, key=key, episode=episode,
                                  index=position, candidate=float(new[i]),
                                  control=float(old[i]), difference=float(delta[i])))
    out = HERE / ('CPU_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    out.mkdir()
    snapshots = out / 'inputs'; snapshots.mkdir()
    for path in [Path(__file__), HERE / 'plan.json', *INPUTS.values()]:
        label = 'higher_' if path == INPUTS['higher'] else 'previous_' if path == INPUTS['previous'] else ''
        shutil.copyfile(path, snapshots / (label + path.name))
    with (out / 'paired_windows.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
        writer.writeheader(); writer.writerows(pairs)
    write(out / 'summary.json', dict(
        completed_utc=datetime.now(timezone.utc).isoformat(), plan_sha256=sha(HERE / 'plan.json'),
        statistics=statistics, numpy_version=np.__version__,
        source_sha256=sha(__file__), cpu_process_seconds=time.process_time() - cpu_start,
        GPU_calls=0, optimizer_updates=0, new_rollouts=0,
        scope=plan['scope'], input_sha256=plan['input_sha256']))
    lines = ['# 固定 clean 验证集的逐 episode 配对检查', '',
             '142 个相同窗口、71 个 episode，每个 episode 两个窗口；只读取已有记录。'
             '比较共同起点10k与锁定15k终点，不选择最优 checkpoint。', '',
             '| 比较（候选减对照） | 指标 | 均值相对变化 | 误差增加/减少的episode | 均值差95% episode重采样区间 |',
             '|---|---|---:|---:|---:|']
    for name, metrics in statistics.items():
        for metric, result in metrics.items():
            low, high = result['episode_bootstrap_95_interval']
            lines.append(f"| {name} | {metric} | {result['relative_mean_difference_percent']:+.3f}% | "
                         f"{result['episodes_increased']}/{result['episodes_decreased']} | [{low:.6g}, {high:.6g}] |")
    lines += ['', '正差表示该动作验证误差增加。区间只描述固定任务内这些验证episode的重采样；'
              '不代表不同训练seed、不代表新任务，也不是闭环成功率的区间。'
              '辅助目标是否更接近与动作误差、OOD控制收益必须分别判断。', '',
              '本分析不使用OOD输入，不新增训练/模型推理/仿真，不改变当前固定评测和checkpoint。'
              '后续决定仍等待完整140条开发评测；不能凭本表宣称控制因果或普遍显著性。', '',
              '[全部逐窗口差值](paired_windows.csv) · [精确数值与来源](summary.json)。', '']
    (out / 'findings.md').write_text('\n'.join(lines))
    print(json.dumps({'output': str(out), 'statistics': statistics}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('prepare', 'run'))
    args = parser.parse_args()
    (prepare if args.stage == 'prepare' else run)()
