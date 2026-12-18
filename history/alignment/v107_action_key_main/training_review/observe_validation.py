"""Summarize newly written validation JSON only, without a model or GPU.

Unchanged points are a no-op. Every distinct source set gets an immutable
snapshot; full142 and the common20subset are never pooled.
"""
import csv
import fcntl
import hashlib
import json
from pathlib import Path
from statistics import mean

from v33.common import digest, now, sha, write
from v107_action_key_main.common import ASSETS, BASE as MAIN, plan
from .snapshot import summarize, signature

BASE = Path(__file__).parent
ARMS = ('none', 'current', 'future')


def table(path, rows):
    if rows:
        with path.open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    with (BASE/'validation_summary.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        p = plan()
        jobs_path = MAIN/'jobs.json'
        job_bytes = jobs_path.read_bytes()
        jobs = json.loads(job_bytes)
        sources = []
        for arm in ARMS:
            folder = ASSETS/arm/('GPU_' + jobs['valid_execution_handles_by_arm'][arm]['raw_job'])
            for path in sorted(folder.glob('validation_*_*.json')):
                sources.append(dict(arm=arm, path=str(path), sha256=sha(path)))
        identity = digest(dict(science_plan_sha256=p['identity_sha256'], sources=sources,
                               observer_source_sha256=sha(__file__)))
        latest = BASE/'validation_latest.json'
        if latest.exists() and json.loads(latest.read_text())['source_identity_sha256'] == identity:
            print('NO_NEW_ACTUAL_VALIDATION_POINTS', identity, flush=True)
            return
        matched, full, readers = [], [], []
        canonical20 = canonical142 = None
        for source in sources:
            path = Path(source['path'])
            arm = source['arm']
            _, scope, step = path.stem.split('_')
            step = int(step)
            value = json.loads(path.read_text())
            selected = [r for r in value['samples'] if r['index'] in p['short_validation_indices']]
            assert len(selected) == 20 and len({r['episode_index'] for r in selected}) == 10
            if canonical20 is None:
                canonical20 = signature(selected)
            assert signature(selected) == canonical20
            matched.append(summarize(arm, step, selected, 'actual20subset_of_full142' if scope == 'full' else 'direct20', path))
            scopes = [('same20', selected)]
            if scope == 'full':
                assert value['windows'] == len(value['samples']) == 142 and value['episodes'] == 71
                if canonical142 is None:
                    canonical142 = signature(value['samples'])
                assert signature(value['samples']) == canonical142
                full.append(summarize(arm, step, value['samples'], 'actualfull142', path))
                scopes.append(('full142', value['samples']))
            for label, rows in scopes:
                for reader in range(8):
                    for view in ('external', 'wrist'):
                        values = [next(m for m in r['key_metrics'] if m['reader'] == reader and m['view'] == view) for r in rows]
                        readers.append(dict(arm=arm, step=step, scope=label, windows=len(rows), reader=reader, view=view,
                            **{key:mean(m[key] for m in values) for key in ('future_KL', 'current_KL', 'repeat_student_future_KL', 'repeat_teacher_future_KL')},
                            source=str(path), source_sha256=source['sha256']))
        assert len({(r['arm'], r['step']) for r in matched}) == len(matched)
        common20 = set.intersection(*[{r['step'] for r in matched if r['arm'] == arm} for arm in ARMS])
        common142 = set.intersection(*[{r['step'] for r in full if r['arm'] == arm} for arm in ARMS])
        assert common20 and common142
        common_step = max(common20)
        common_full_step = max(common142)
        record = dict(utc=now(), status='completed_actual_available_validation_summary_not_completed_training',
            science_plan_sha256=p['identity_sha256'], source_identity_sha256=identity, observer_source_sha256=sha(__file__),
            current_handle_snapshot_sha256=hashlib.sha256(job_bytes).hexdigest(), valid_handles=jobs['valid_execution_handles_by_arm'],
            latest_common20_step=common_step, latest_common_full142_step=common_full_step,
            same20_records=matched, full142_records=full, all_reader_view_means=readers, sources=sources,
            new_training_updates=0, new_rollouts=0, checkpoint_selection_unchanged=True,
            scope='Actual completed JSON only; same fixed20/10episodes and full142/71episodes kept separate, all8readers/bothviews, no future points imputed. Own auxiliary targets differ; no control or convergence inference.')
        snapshot = BASE/('validation_snapshot_' + identity[:16] + '.json')
        assert not snapshot.exists()
        write(snapshot, record)
        write(latest, dict(result=str(snapshot), sha256=sha(snapshot), source_identity_sha256=identity))
        table(BASE/'validation_matched20_latest.csv', matched)
        table(BASE/'validation_full142_latest.csv', full)
        table(BASE/'validation_readers_latest.csv', readers)
        lines = ['# 当前有效作业：实际验证记录', '', record['utc'], '',
            f'最新三个条件都有结果的同20窗口点：step{common_step}；完整142窗口的共同点：step{common_full_step}。只读已完成测量，不执行模型。', '',
            '| 条件 | 同预算step | 动作FM | 相对自身C0 | 自身辅助KL相对C0 | 共同futureKL：外部 / 腕部 |',
            '|---|---:|---:|---:|---:|---:|']
        for arm in ARMS:
            a = next(r for r in matched if r['arm'] == arm and r['step'] == 0)
            b = next(r for r in matched if r['arm'] == arm and r['step'] == common_step)
            aux = 'not used' if arm == 'none' else f"{(b['own_auxiliary_KL']/a['own_auxiliary_KL']-1)*100:+.3f}%"
            lines.append(f"| {arm} | {common_step} | {b['action_FM']:.9f} | {(b['action_FM']/a['action_FM']-1)*100:+.3f}% | {aux} | {b['external_future_KL']:.9f} / {b['wrist_future_KL']:.9f} |")
        lines += ['', '## 完整142窗口/71episodes：三组都有实测的最新共同点', '',
            '| 条件 | 同预算step | 动作FM | 相对自身C0 | 自身辅助KL相对C0 |',
            '|---|---:|---:|---:|---:|']
        for arm in ARMS:
            a = next(r for r in full if r['arm'] == arm and r['step'] == 0)
            b = next(r for r in full if r['arm'] == arm and r['step'] == common_full_step)
            aux = 'not used' if arm == 'none' else f"{(b['own_auxiliary_KL']/a['own_auxiliary_KL']-1)*100:+.3f}%"
            lines.append(f"| {arm} | {common_full_step} | {b['action_FM']:.9f} | {(b['action_FM']/a['action_FM']-1)*100:+.3f}% | {aux} |")
        lines += ['', '这是单seed、固定20窗口/10episodes的离线FM目标。current/future辅助目标不同，不能按各自原始KL排名；完整142窗口曲线另列。C0见过libero_all，后训练308cleantrain/71validation隔离不等于发布前完全未见。', '',
            '所有1k/2k及后续真实点全部保留。较早的小幅动作FM优势可能回升；辅助目标持续改善不等于动作或OOD成功率提高。训练充分性/平台期与控制收益仍待固定完整验证和闭环实验。缺测点保持缺测，不插值成实测，也不把同一窗口的重复噪声视为独立示范。', '',
            '保持现有20k预算、同C0、原生784、主要action架构/教师/LR/lambda/数据；四个checkpoint只按full142clean动作FM选点。旧失败32不续训。新clean/OOD rollout尚未运行，旧基线5k确定性重现不计新seed或alignment收益。', '',
            '[同20全部实际点](validation_matched20_latest.csv) · [完整142全部实际点](validation_full142_latest.csv) · [所有reader与视角](validation_readers_latest.csv) · [本次不可变来源快照](' + snapshot.name + ') · [当前训练](../STATUS.md)。']
        (BASE/'validation_latest.md').write_text('\n'.join(lines) + '\n')
        print(json.dumps(dict(status=record['status'], latest_common20_step=common_step, latest_common_full142_step=common_full_step,
            measured20_points=len(matched), measured142_points=len(full),
            fair_common20=[{k:r[k] for k in ('arm','step','action_FM','own_auxiliary_KL','external_future_KL','wrist_future_KL')} for r in matched if r['step'] == common_step],
            source_snapshot=str(snapshot), new_rollouts=0), indent=2), flush=True)


if __name__ == '__main__':
    main()
