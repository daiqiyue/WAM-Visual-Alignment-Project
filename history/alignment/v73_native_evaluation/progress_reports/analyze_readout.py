"""CPU reduction of frozen plot-snapshot validation records; no model execution."""
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ARMS = ('none', 'current', 'future')


def main():
    snapshot = json.loads((HERE / 'latest.json').read_text())
    assert snapshot['status'] == 'completed_CPU_snapshot'
    assert snapshot['capacity_before_write']['passed']
    assert snapshot['new_training_updates'] == snapshot['new_scored_rollouts'] == 0
    output = Path(snapshot['artifacts']) / 'readout_analysis'
    output.mkdir(exist_ok=False)
    measurements = {}
    provenance = []
    for source in snapshot['sources']:
        path = Path(source['path'])
        if path.name != 'validation_curve.jsonl':
            continue
        with path.open('rb') as stream:
            raw = stream.read(source['complete_prefix_bytes'])
        assert hashlib.sha256(raw).hexdigest() == source['complete_prefix_sha256']
        provenance.append(source)
        arm = path.parent.name.split('_to')[0]
        assert arm in ARMS
        for line in raw.splitlines():
            record = json.loads(line)
            assert record['windows'] == 142 and record['episodes'] == 71
            key = arm, record['step']
            if key in measurements:
                assert measurements[key] == record, ('Resume-boundary mismatch', key)
            measurements[key] = record
    steps = sorted(set.intersection(*[
        {step for arm_, step in measurements if arm_ == arm} for arm in ARMS]))
    assert steps and steps[0] == 0
    initial = [measurements[arm, 0]['common_true_time_metrics_by_reader'] for arm in ARMS]
    assert initial[0] == initial[1] == initial[2]
    raw_rows, aggregate = [], []
    for (arm, step), record in sorted(measurements.items()):
        readers = record['common_true_time_metrics_by_reader']
        assert len(readers) == 8
        for time in ('current', 'near_future'):
            if readers[0][time] is None:
                continue
            for camera in ('external', 'wrist'):
                for metric in readers[0][time][camera]:
                    values = [reader[time][camera][metric] for reader in readers]
                    for reader, value in enumerate(values):
                        raw_rows.append(dict(arm=arm, step=step, reader=reader, time=time,
                                             camera=camera, metric=metric, value=value))
                    aggregate.append(dict(arm=arm, step=step, time=time, camera=camera,
                                          metric=metric, mean_over_readers=mean(values),
                                          reader_min=min(values), reader_max=max(values)))
    for filename, rows in [('readout_raw.csv', raw_rows), ('readout_reader_mean.csv', aggregate)]:
        with (output / filename).open('x') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    latest = steps[-1]
    def metric(arm, camera, name, step=latest):
        return mean(x['near_future'][camera][name]
                    for x in measurements[arm, step]['common_true_time_metrics_by_reader'])
    table = []
    for arm in ARMS:
        for camera in ('external', 'wrist'):
            table.append(dict(arm=arm, camera=camera, step=latest,
                future_MSE=metric(arm, camera, 'MSE'),
                repeat_teacher_MSE=metric(arm, camera, 'repeat_current_teacher_MSE'),
                future_cosine=metric(arm, camera, 'cosine'),
                repeat_teacher_cosine=metric(arm, camera, 'repeat_current_teacher_cosine'),
                predicted_delta_MSE=metric(arm, camera, 'predicted_delta_MSE'),
                zero_delta_MSE=metric(arm, camera, 'zero_delta_MSE'),
                future_MSE_change_pct=100 * (metric(arm, camera, 'MSE') /
                                           metric(arm, camera, 'MSE', 0) - 1)))
    summary = dict(status='completed_CPU_reduction', utc=datetime.now(timezone.utc).isoformat(),
        snapshot=str(Path(snapshot['artifacts']) / 'snapshot.json'), sources=provenance,
        source_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        matched_steps=steps, latest_matched_step=latest, measurements=table,
        raw_rows=len(raw_rows), validation_windows=142, validation_episodes=71,
        new_training_updates=0, new_teacher_forwards=0, new_rollouts=0,
        interpretation='Eight readers share examples and are not eight independent trials. '
                       'Repeat-current teacher is a privileged offline reference, never policy input. '
                       'Readout fit, convergence, and control success are distinct claims.')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    text = ['# 原生接口对齐：共同验证进展', '',
            f'固定142窗/71独立validation episodes，三组共同完成至{latest}步。CPU读取已有测量，0更新、0新教师前向、0闭环。', '',
            '| 分支 | 相机 | 未来MSE | 重复当前教师MSE | 预测变化MSE | 零变化MSE | 未来MSE相对起点 |',
            '|---|---|---:|---:|---:|---:|---:|']
    for row in table:
        text.append('| {arm} | {camera} | {future_MSE:.6f} | {repeat_teacher_MSE:.6f} | '
                    '{predicted_delta_MSE:.6f} | {zero_delta_MSE:.6f} | {future_MSE_change_pct:+.4f}% |'.format(**row))
    text += ['', '全部8个实际action reader先分别保留，再报告均值；它们共享同一批验证样本，不能当作8次独立实验。',
             '重复当前教师是离线特权参照，推理不输入教师；零变化只表示预测教师特征变化为0。',
             '不以不同目标的辅助loss绝对值横向排名，不把特征改善等同控制收益。',
             '逐reader原始数据、共同起点与续段边界精确检查已保留；尚无新clean/OOD成功率。']
    (output / 'findings.md').write_text('\n'.join(text) + '\n')
    pointer = dict(summary=str(output / 'summary.json'), report=str(output / 'findings.md'),
                   latest_matched_step=latest, raw_rows=len(raw_rows))
    (HERE / 'readout_all_arms_latest.json').write_text(json.dumps(pointer, indent=2) + '\n')
    print(json.dumps(pointer))


if __name__ == '__main__':
    main()
