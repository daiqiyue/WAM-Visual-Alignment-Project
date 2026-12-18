"""CPU-only, source-linked readback; never selects a model using Plus outcomes."""
import csv
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDY = ROOT / 'alignment/teacher_mean_alignment'
ARMS = ('mean_none', 'mean_task', 'mean_teacher')
LABELS = ('No new alignment', 'Task-mean control', 'V-JEPA2 mean alignment')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def teacher_direction(reports, offsets):
    """Recover mean (student A - student B) dot image-dependent target per dimension."""
    episodes, contrasts = [], []
    for offset in offsets:
        windows = {}
        for arm, report in reports.items():
            paths = [p for p in report['sources'] if Path(p).name == f'validation_{10000 + offset}.json']
            assert len(paths) == 1 and sha(paths[0]) == report['sources'][paths[0]]
            rows = json.loads(Path(paths[0]).read_text())['windows']
            windows[arm] = {(r['index'], r['episode'], r['key']): r for r in rows}
            assert len(rows) == len(windows[arm]) == 142
        assert windows['mean_teacher'].keys() == windows['mean_task'].keys() == windows['mean_none'].keys()
        for control in ('mean_task', 'mean_none'):
            for view, camera in enumerate(('external', 'wrist')):
                by_episode = defaultdict(list)
                energy_deltas, teacher_error_deltas = [], []
                for key, a in windows['mean_teacher'].items():
                    b = windows[control][key]
                    # Difference of squared distances cancels the shared squared teacher norm.
                    energy_delta = a['task_mean_MSE'][view] - b['task_mean_MSE'][view]
                    teacher_mse_delta = a['teacher_mean_MSE'][view] - b['teacher_mean_MSE'][view]
                    energy_deltas.append(energy_delta)
                    teacher_error_deltas.append(teacher_mse_delta)
                    by_episode[key[1]].append((energy_delta - teacher_mse_delta) / 2)
                assert len(by_episode) == 71 and all(len(v) == 2 for v in by_episode.values())
                values = [mean(v) for v in by_episode.values()]
                if offset == 0:
                    assert all(x == 0 for x in values)
                labels = dict(new_updates=offset, control=control, camera=camera)
                episodes.extend(dict(**labels, episode=ep, mean_delta_dot=mean(v))
                                for ep,v in sorted(by_episode.items()))
                contrasts.append(dict(**labels, mean_delta_dot=mean(values), median_delta_dot=median(values),
                                      mean_delta_student_energy=mean(energy_deltas),
                                      mean_delta_teacher_MSE=mean(teacher_error_deltas),
                                      positive_episodes=sum(x>0 for x in values),
                                      negative_episodes=sum(x<0 for x in values), episodes=len(values)))
    return episodes, contrasts


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    out = HERE / ('readback_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    out.mkdir()
    reports, all_rows, summaries, sources = {}, [], [], {}
    for arm, label in zip(ARMS, LABELS):
        ptr = json.loads((STUDY / 'progress_readback' / f'{arm}_BOUNDARY_LATEST.json').read_text())
        assert sha(ptr['summary']) == ptr['sha256']
        d = json.loads(Path(ptr['summary']).read_text())
        assert d['arm'] == arm and not d['full_study_complete']
        plan_path = STUDY / 'training_plans' / f'{arm}.json'
        plan = json.loads(plan_path.read_text())
        expected = [0, plan['qualification_retained_updates'], *plan['validation_offsets']]
        observed = [v['new_updates'] for v in d['validation']]
        assert observed == [v for v in expected if v <= d['retained_new_updates']]
        sources[str(plan_path)] = sha(plan_path)
        reports[arm] = d
        sources[ptr['summary']] = ptr['sha256']
        for row in d['validation']:
            all_rows.append(dict(arm=arm, **row))
        latest = d['validation'][-1]
        summaries.append(dict(arm=arm, label=label,
            actual_saved_new_updates=d['retained_new_updates'],
            unique_train_windows=d['actual_unique_windows'],
            actual_train_episodes=d['actual_train_episodes'],
            actual_video_updates=d['actual_video_updates'],
            latest_validation_offset=latest['new_updates'],
            validation_action_FM=latest['action_fm'],
            validation_six_arm_MAE=latest['action_mae'],
            new_clean_success_rate=None, new_Plus_success_rate=None))
    common = sorted(set.intersection(*(
        {v['new_updates'] for v in reports[a]['validation']} for a in ARMS)))
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    keys = ('action_fm', 'action_mae', 'teacher_mean', 'task_mean')
    titles = ('Validation action flow loss', 'Validation normalized six-arm MAE',
              'Predicted C0 current K/V mean MSE', 'Task-centroid current K/V mean MSE')
    for ax, key, title in zip(axes.flat, keys, titles):
        for arm, label in zip(ARMS, LABELS):
            rows = [v for v in reports[arm]['validation'] if v['new_updates'] in common]
            values = [v[key] if key in ('action_fm', 'action_mae') else
                      (v[key + '_external'] + v[key + '_wrist']) / 2 for v in rows]
            ax.plot(common, values, '-o', markersize=4, label=label)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('New optimizer updates')
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle('Matched validation | 142 windows / 71 held-out episodes', fontsize=11)
    fig.tight_layout()
    fig.savefig(out / 'matched_validation.png', dpi=180)
    fig.savefig(out / 'matched_validation.svg')
    plt.close(fig)
    episode_rows, direction = teacher_direction(reports, common)
    for name, rows in [('validation_all_measured.csv', all_rows), ('progress.csv', summaries),
                       ('teacher_direction_by_episode.csv', episode_rows), ('teacher_direction.csv', direction)]:
        with (out / name).open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    result = dict(utc=datetime.now(timezone.utc).isoformat(), status='completed_CPU_readback',
                  sources=sources, methods=summaries, matched_validation_offsets=common,
                  no_new_closedloop_results=True, no_configuration_or_checkpoint_selected=True,
                  inference='Offline validation measures fit on clean data. Direct, paired rollouts measure task completion under perturbations.')
    (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    (out / 'findings.md').write_text(
        '# 本轮恢复后的真实进展\n\n'
        + '，'.join(f"{s['label']} 已保存 {s['actual_saved_new_updates']:,} 步" for s in summaries)
        + '。三组均从 v184 第 10,000 步的权重和 AdamW 状态开始，仅以 clean LIBERO-10 继续训练。发布基座见过 libero_all。\n\n'
        + '配对曲线画出三组均已测量的更新步数 ' + '、'.join(map(str, common))
        + '。每个点使用同一批 71 个独立验证 episode 的 142 个窗口。完整实测值见 validation_all_measured.csv。\n\n'
        + '图中的动作误差和对齐误差衡量 clean 验证集上的拟合。OOD 控制收益须用锁定案例的闭环任务完成数判断。\n')
    with (out / 'findings.md').open('a') as stream:
        stream.write('\n## 教师是否让表示朝图像对应的目标移动\n\n'
                     '同一验证窗口、同一相机，令 x 为标准化的动作 K/V 均值，t 为冻结教师从该场景预测的任务中心化目标。'
                     '日志中的两项误差是 mean(x²) 和 mean((x−t)²)。两模型的前者之差减去后者之差，再除以 2，'
                     '得到 mean((x教师组−x对照组)·t)，精度取决于原 FP32 均值记录。'
                     '正数表示沿该窗口教师目标方向的相对变化，可能来自幅度或方向。'
                     '每个 episode 对两个窗口取均值。下表为最新共同步数，完整已测步数和逐 episode 结果见相邻 CSV。\n\n'
                     '| 对照 | 相机 | 平均投影变化 | 正方向 episode |\n|---|---|---:|---:|\n')
        for row in direction:
            if row['new_updates'] == common[-1]:
                stream.write(f"| {row['control']} | {row['camera']} | {row['mean_delta_dot']:+.6g} | "
                             f"{row['positive_episodes']}/{row['episodes']} |\n")
    pointer = dict(path=str(out / 'summary.json'), sha256=sha(out / 'summary.json'),
                   findings=str(out / 'findings.md'), figure=str(out / 'matched_validation.png'))
    (HERE / 'LATEST.json').write_text(json.dumps(pointer, indent=2) + '\n')
    print(json.dumps(pointer), flush=True)


if __name__ == '__main__':
    main()
