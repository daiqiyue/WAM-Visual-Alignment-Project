"""Compare an already produced fixed validation point, without model calls."""
from argparse import ArgumentParser
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess

BASE = Path(__file__).resolve().parents[1]
PREVIOUS = BASE.parent / 'native_kv_alignment_followup'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = ArgumentParser()
    parser.add_argument('step', type=int, choices=(11000, 12500))
    step = parser.parse_args().step
    old_result = read(PREVIOUS / 'training_verified.json')['result']
    old_dirs = [Path(v['path']).parent for v in old_result['segments']]
    old_paths = [d / f'validation_{step}.json' for d in old_dirs
                 if (d / f'validation_{step}.json').exists()]
    assert len(old_paths) == 1
    directories = list((BASE / 'training').glob('GPU_7273785_attempt_*'))
    paths = [d / f'validation_{step}.json' for d in directories
             if (d / f'validation_{step}.json').exists()]
    assert len(paths) == 1
    new_path = paths[0]
    initial_path = new_path.with_name('validation_10000.json')
    old, new, initial = read(old_paths[0]), read(new_path), read(initial_path)
    assert len(old['windows']) == len(new['windows']) == 142
    assert old['episodes'] == new['episodes'] == 71
    assert old['auxiliary_windows'] == new['auxiliary_windows'] == 20
    assert [(v['index'], v['key'], v['episode']) for v in old['windows']] == [
        (v['index'], v['key'], v['episode']) for v in new['windows']]
    metrics = {}
    for key in ('action_fm', 'action_mae', 'first_four', 'auxiliary'):
        metrics[key] = dict(initial=initial[key], low_weight=old[key], higher_weight=new[key],
            percent_vs_lower_weight=100 * (new[key] / old[key] - 1),
            percent_vs_initial=100 * (new[key] / initial[key] - 1))
    paired = {}
    for key in ('action_fm', 'mae', 'first_four', 'auxiliary'):
        pairs = [(a, b) for a, b in zip(old['windows'], new['windows']) if a[key] is not None]
        assert len(pairs) == (20 if key == 'auxiliary' else 142)
        episodes = sorted({a['episode'] for a, _ in pairs})
        delta = {str(e): statistics.mean(b[key] - a[key] for a, b in pairs if a['episode'] == e)
                 for e in episodes}
        paired[key] = dict(windows=len(pairs), episodes=len(episodes),
            windows_lower=sum(b[key] < a[key] for a, b in pairs),
            windows_higher=sum(b[key] > a[key] for a, b in pairs),
            windows_equal=sum(b[key] == a[key] for a, b in pairs),
            episode_mean_delta=delta, episodes_lower=sum(v < 0 for v in delta.values()),
            episodes_higher=sum(v > 0 for v in delta.values()))
    plan = read(BASE / 'execution_plan.json')
    qualification = read(BASE / 'qualification_verified.json')['results']['joint_current_key_value']
    paths = [Path(qualification['updates_path'])]
    paths += [d / 'updates.jsonl' for d in sorted(directories) if (d / 'updates.jsonl').exists()]
    rows = []
    for path in paths:
        raw = path.read_text()
        lines = raw.splitlines()
        for index, line in enumerate(lines):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                assert index == len(lines) - 1 and not raw.endswith('\n')
    count = step - 10000
    rows = rows[:count]
    assert len(rows) == count
    for actual, expected in zip(rows, plan['schedule'][:count]):
        assert actual['step'] == expected['index'] + 1
        assert actual['key'] == expected['reference']['key'] and actual['weight'] == .01
        assert all(math.isfinite(actual[k]) for k in ('action', 'auxiliary', 'gradient_norm'))
        assert actual['video'] is None or math.isfinite(actual['video'])
    coverage = dict(retained_updates_verified=count, unique_windows=len({r['key'] for r in rows}),
        episodes=len({r['window']['episode_index'] for r in plan['schedule'][:count]}),
        all_selected_train_split=all(r['window']['split'] == 'train' for r in plan['schedule'][:count]),
        steps_per_task={str(i): sum(r['window']['task_index'] == i for r in plan['schedule'][:count])
                        for i in range(10)})
    out = BASE / 'progress_readback' / f'validation_{step}'
    if out.exists():
        assert step == 11000
        previous = read(out / 'summary.json')
        for key, values in metrics.items():
            assert values['initial'] == previous['metrics'][key]['initial_10000']
            assert values['low_weight'] == previous['metrics'][key]['low_weight_11000']
            assert values['higher_weight'] == previous['metrics'][key]['higher_weight_11000']
        assert paired == previous['paired'] and coverage == previous['coverage']
        print('Existing1000-update readback independently reproduced; no files overwritten.')
        return
    out.mkdir()
    for name, path in [('lower_weight.json', old_paths[0]), ('higher_weight.json', new_path),
                       ('initial.json', initial_path)]:
        (out / name).write_bytes(path.read_bytes())
    result = dict(utc=datetime.now(timezone.utc).isoformat(),
        status='actual_interim_validation_not_final_training_or_checkpoint_audit', step=step,
        metrics=metrics, paired=paired, coverage=coverage,
        input_sources={str(p): sha(p) for p in [old_paths[0], new_path, initial_path, Path(__file__)]},
        job_observation=subprocess.check_output(['squeue', '-h', '-j', '7273785',
                          '-o', '%i|%T|%M|%N'], text=True).strip(),
        per_camera_alignment_metrics='unavailable in these existing logs',
        additional_GPU_calls=0, new_optimizer_updates_by_analysis=0, new_rollouts=0,
        decision='Keep frozen5000 endpoint and fixed140 development; no interim checkpoint selection.')
    (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    lines = [f'# 新增{count}步：固定验证点实际配对', '',
        '| 指标（越低越好） | 共同10k | 0.001 | 0.01 | 0.01相对0.001 |',
        '|---|---:|---:|---:|---:|']
    for key, v in metrics.items():
        lines.append(f'| {key} | {v["initial"]:.9f} | {v["low_weight"]:.9f} | '
                     f'{v["higher_weight"]:.9f} | {v["percent_vs_lower_weight"]:+.3f}% |')
    lines += ['', f'动作验证142窗口/71episodes；KL仅20窗口/10episodes。'
              f'前{count}训练更新核对通过，覆盖{coverage["unique_windows"]}个不同窗口、'
              f'{coverage["episodes"]}个训练episodes。重复窗口不是新示范。', '',
        '这是原计划已有验证的只读配对，不增加GPU调用，也不代表checkpoint/cold-restore已审核完成。'
        '辅助loss与动作误差均不能直接当作闭环控制收益；保持原定5000终点和140开发案例，不依本中途点改因素或选模型。', '',
        '[原始点、逐窗口和episode差值、来源哈希](summary.json)。', '']
    (out / 'findings.md').write_text('\n'.join(lines))
    print(json.dumps(dict(metrics=metrics, coverage=coverage), indent=2))


if __name__ == '__main__':
    main()
