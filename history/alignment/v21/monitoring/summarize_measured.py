"""CPU-only report from actual plotted/logged points; never launch model jobs."""
import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
from v21.common import HERE as BASE, ROOT, MODES, read, sha
from v21.evaluation.common import ORDER, LABELS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--step', type=int, required=True)
    parser.add_argument('--CPU-job', required=True)
    args = parser.parse_args()
    out = BASE / 'monitoring' / f'actual{args.step}_CPU_{args.CPU_job}'
    report = read(out / 'summary.json')
    assert report['step'] == args.step and report['CPU_job'] == args.CPU_job
    raw = subprocess.check_output(['sacct', '-n', '-P', '-j', args.CPU_job,
        '--format=JobID,State,ElapsedRaw,ExitCode'], text=True)
    row = next(s.split('|') for s in raw.splitlines() if s.split('|')[0] == args.CPU_job)
    assert row[1] == 'COMPLETED' and row[3] == '0:0'
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    # Viewing is a separate real action, so this helper requires a written receipt.
    review = read(out / 'AI_image_review.json')
    assert len(review['AI_images_actually_viewed']) == 2 and review['human_reviews'] == 0
    for image in review['AI_images_actually_viewed']:
        assert sha(image['path']) == image['sha256']
    coverage, extra, endpoints, own_previous = {}, [], {}, None
    fields = ['mean_' + domain + '_' + kind for domain in ['photometric', 'official_optical', 'background']
              for kind in ['memory_error', 'readout_error']]
    for setting, mode in zip(ORDER, [*MODES, *MODES]):
        parent = ROOT / 'alignment/v16' if setting.startswith('old_') else BASE
        label = 'native5000_attempt0' if setting.startswith('old_') else 'optical_background5000_attempt0'
        directory = parent / 'outputs' / label / mode / 'seed0'
        for step in report['validation_steps']:
            value = read(directory / f'validation_{step:05d}.json')
            extra.append(dict(setting=setting, step=step, windows=value['windows'],
                              **{field: value[field] for field in fields}))
            if step == args.step:
                endpoints[setting] = value
        if setting.startswith('new_'):
            updates = [json.loads(line) for line in (directory / 'updates.jsonl').read_text().splitlines()[:args.step]]
            assert len(updates) == args.step
            check = directory / f'validation{args.step}_instrumentation.json'
            if args.step in [500, 1000, 2000, 3500]:
                assert read(check)['passed']
            coverage[mode] = dict(actual_optimizer_updates=len(updates),
                unique_episodes=len({u['episode_index'] for u in updates}),
                unique_windows=len({u['sample'] for u in updates}),
                video_FM_updates=sum(u['video_loss'] is not None for u in updates),
                global_clip_count=sum(u['grad_norm'] > 1 for u in updates),
                milestone_instrumentation=('passed' if check.exists() else 'native_core_no_separate_instrumentation_at_this_step'),
                retained_checkpoint_exists=(directory / f'step_{args.step:05d}_locked.pt').exists())
            if setting == 'new_memory':
                previous_step = report['validation_steps'][-2]
                own_previous = read(directory / f'validation_{previous_step:05d}.json')
    previous_deltas = {field: 100 * (endpoints['new_memory'][field] / own_previous[field] - 1)
                       for field in ['mean_action_loss', 'mean_photometric_action_loss',
                           'mean_official_optical_action_loss', 'mean_background_action_loss',
                           'mean_video_loss', 'mean_alignment_loss']}
    with (out / 'additional_existing_log_memory_and_readout.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(extra[0]))
        writer.writeheader()
        writer.writerows(extra)
    findings = dict(state=f'actual{args.step}_validation_reported_training_admission_separate',
        checked_UTC=now, CPU_job=args.CPU_job, CPU_allocated_seconds=int(row[2]),
        report_source_sha256=sha(Path(__file__)), raw_training_rows=report['raw_training_rows'],
        new_model_rows=2 * args.step, reused_reference_rows=2 * args.step,
        actual_coverage_by_arm=coverage, paired_differences=report['differences'],
        new_Memory_previous_step=previous_step,
        new_Memory_previous_to_current_relative_percent=previous_deltas,
        auxiliary_existing_logged_scope=fields, AI_images_reviewed=2, human_reviews=0,
        new_GPU_plot_seconds=0, new_success_rate=None, goal_achieved=False)
    with (out / 'findings.json').open('x') as stream:
        stream.write(json.dumps(findings, ensure_ascii=False, indent=2) + '\n')
    lines = [f'# v21：{args.step:,}步实际验证进展', '',
        f"时间：{now}。CPU{args.CPU_job}实际COMPLETED{row[2]}秒。"
        f"四设置各{args.step:,}行训练日志，共{report['raw_training_rows']:,}行，其中两新模型{2 * args.step:,}行、"
        f"两旧参考{2 * args.step:,}行；不是新增{report['raw_training_rows']:,}步。两图实际AI查看，人类0，无新GPU模型计算。", '',
        '真实验证时点：' + '/'.join(str(s) for s in report['validation_steps']) + '。原始点与原始训练散点保留，平滑线仅辅助。', '',
        '完整训练与恢复终审状态以continuation.json为准。两组独立C0；闭环只用预先锁定5,000 checkpoint。'
        '不根据当前曲线改教师、动作头、LR、权重或选点。', '',
        json.dumps(coverage, ensure_ascii=False, indent=2), '',
        '| 对照 → 方法 | 指标 | 相对变化 | 更低/更高dataset任务 |', '|---|---|---:|---|']
    for difference in report['differences']:
        lines.append(f"| {difference['control']} → {difference['method']} | {difference['metric']} | "
            f"{difference['relative_percent']:+.3f}% | {difference['lower_dataset_tasks']}/{difference['higher_dataset_tasks']} |")
    lines += ['', f'新Memory从自身{previous_step:,}至{args.step:,}的验证变化：', '',
        json.dumps(previous_deltas, ensure_ascii=False, indent=2), '',
        '| Supplementary own-clean metric | Old aug | Old Memory | New aug | New Memory |', '|---|---:|---:|---:|---:|']
    for field in fields:
        lines.append('| ' + field + ' | ' + ' | '.join(f'{endpoints[s][field]:.8f}' for s in ORDER) + ' |')
    lines += ['', '补充量只整理原日志已经算过的memory/readout误差，不增加142主指标或选择checkpoint。'
        'clean目标随模型变化，不能称为固定教师收敛证据；不同训练图像分布的训练MSE不直接排名。'
        '当前/未来/相机未单独记录的拆分不补造。', '',
        f"![Raw validation points]({report['figures']}/validation_raw_points.png)", '',
        f"![Raw train points]({report['figures']}/training_raw_and_smooth.png)", '',
        '原20窗口/10保留episode曲线与142窗口/71episode端点分开。下降不等于闭环成功，'
        '不自动扩seed或续步数。新闭环结果尚不在本报告中；80新＋80旧按固定协议执行。'
        'C0见过libero_all，后训练仅LIBERO-10；v3final/140预留不运行，旧负结果保留，目标尚未达。']
    with (out / 'report.md').open('x') as stream:
        stream.write('\n'.join(lines) + '\n')
    print(json.dumps(dict(report=str(out / 'report.md'), coverage=coverage,
                         previous_to_current_relative_percent=previous_deltas), ensure_ascii=False))


if __name__ == '__main__':
    main()
