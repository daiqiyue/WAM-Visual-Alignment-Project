"""CPU-only comparison of all ten already fixed, already measured metrics."""
import csv
import datetime
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'alignment/v27'
SOURCE = BASE / 'validation71/evidence'
OUT = BASE / 'analysis/evidence/final142_full_pair'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert not OUT.exists(), 'Preserve every completed analysis; do not overwrite'
    plan = json.loads((SOURCE / 'offline_plan.json').read_text())
    keys = plan['reported_metrics']
    assert len(keys) == 10 and plan['windows'] == 142 and plan['episodes'] == 71
    tables, admitted, hashes = {}, {}, {}
    for setting in ['full_aug', 'full_memory']:
        proof_path = SOURCE / f'{setting}_admission.json'
        proof = json.loads(proof_path.read_text())
        assert proof['passed'] and proof['windows'] == 142 and proof['episodes'] == 71
        assert proof['plan_sha256'] == plan['identity_sha256']
        assert proof['original20_scalar_checks'] == 313
        admitted[setting] = proof
        path = SOURCE / f'{setting}_paired_windows.csv'
        hashes[str(proof_path)] = sha(proof_path)
        hashes[str(path)] = sha(path)
        table = {}
        with path.open() as f:
            for row in csv.DictReader(f):
                key = (row['sample'], int(row['task_index']), row['metric'])
                value = float(row['method_value'])
                assert math.isfinite(value)
                if key in table:
                    assert table[key] == value, 'Reused controls must not duplicate or change method values'
                table[key] = value
        assert len(table) == 142 * 10
        tables[setting] = table
    assert tables['full_aug'].keys() == tables['full_memory'].keys()
    rows, summary = [], []
    for metric in keys:
        field = metric[5:]
        selected = sorted(k for k in tables['full_aug'] if k[2] == field)
        assert len(selected) == 142
        samples = {k[0] for k in selected}
        assert len(samples) == 142
        aggregate = {}
        for setting in tables:
            table = tables[setting]
            groups = {}
            for key in selected:
                groups.setdefault(key[1], []).append(table[key])
            assert len(groups) == 10
            micro = statistics.mean(table[k] for k in selected)
            macro = statistics.mean(statistics.mean(x) for x in groups.values())
            original = next(x for x in admitted[setting]['aggregates'] if x['metric'] == metric)
            assert math.isclose(micro, original['window_micro_mean'], rel_tol=1e-12, abs_tol=1e-12)
            assert math.isclose(macro, original['equal10_dataset_task_macro_mean'], rel_tol=1e-12, abs_tol=1e-12)
            aggregate[setting] = {'micro': micro, 'macro': macro}
        entry = {'metric': metric, **aggregate}
        for kind in ['micro', 'macro']:
            a, b = aggregate['full_aug'][kind], aggregate['full_memory'][kind]
            entry[f'{kind}_relative_percent'] = 100 * (b / a - 1) if a else None
        summary.append(entry)
        for sample, task, name in selected:
            a, b = tables['full_aug'][(sample, task, name)], tables['full_memory'][(sample, task, name)]
            rows.append({'sample': sample, 'dataset_task_index': task, 'metric': metric,
                         'full_aug': a, 'full_memory': b, 'difference': b - a})
    OUT.mkdir(parents=True)
    with (OUT / 'all1420_metric_pairs.csv').open('x') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        'state': 'completed_CPU_all_predeclared_metrics_existing_measurements_only',
        'checked_UTC': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'analysis_timing': 'Descriptive full-versus-full calculation after completed admissions; ten metrics fixed in original offline plan. No new preregistration claim.',
        'plan_sha256': plan['identity_sha256'], 'windows': 142, 'episodes': 71,
        'metric_window_pairs': 1420, 'reused_control_duplicates_removed': True,
        'all_original_aggregates_reconstructed': True, 'metrics': summary,
        'source_hashes': {**hashes, str(SOURCE / 'offline_plan.json'): sha(SOURCE / 'offline_plan.json'),
                          str(Path(__file__).resolve()): sha(Path(__file__).resolve())},
        'checkpoints': {k: v['checkpoint_sha256'] for k, v in admitted.items()},
        'allocated_validation_GPU_seconds': sum(v['allocated_GPU_seconds'] for v in admitted.values()),
        'new_GPU_jobs': 0, 'new_training_updates': 0, 'new_rollouts': 0,
        'success_rate': None, 'goal_achieved': False,
        'limits': '142 windows are not142 independent episodes. Dataset-task macro is not perturbation macro success. Fixed C0 memory reference is not a semantic accuracy label. Do not infer control benefit from FM or consistency. Original20 curve remains separate.'}
    with (OUT / 'summary.json').open('x') as f:
        json.dump(result, f, indent=2)
    lines = ['# 两个完整动作专家：142窗口离线配对', '',
             '两组GPU/CPU完整性检查均通过。71独立验证episode的142窗口，所有10项预定指标全部保留；去除旧对照重复行后共1,420个指标窗口配对，重建的micro和10数据任务macro与原终审精确一致。此CPU汇总在终审后计算，原指标事先固定，不声称这是一次新的预注册。', '',
             '| Metric | Full Aug micro | Full Memory micro | Relative change | Task macro relative change |',
             '|---|---:|---:|---:|---:|']
    for row in summary:
        lines.append(f'| {row["metric"]} | {row["full_aug"]["micro"]:.8f} | {row["full_memory"]["micro"]:.8f} | {row["micro_relative_percent"]:+.2f}% | {row["macro_relative_percent"]:+.2f}% |')
    lines += ['', '这里的alignment_loss是official-optical域的自身clean Memory差异，不是全部混合训练均值。固定C0参考的clean偏离明显增大，说明Memory组改变了表示；这本身不证明语义损坏、坍缩或控制收益。自身clean目标与固定C0目标不能混称。', '',
              'GPU验证共714秒，已在两个原任务中完成；本次CPU汇总无新GPU、更新或rollout。动作FM来自固定离线训练噪声协议，不能当作真实闭环动作误差。20窗口训练曲线与142窗口终点分别报告。C0发布预训练见过libero_all。']
    (OUT / 'findings_zh.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'state': result['state'], 'windows': 142, 'episodes': 71,
                      'all10_metrics': summary, 'output': str(OUT)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
