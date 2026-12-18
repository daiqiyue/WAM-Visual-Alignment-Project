"""Read completed evidence only; no training, evaluation or GPU imports."""
import csv
import datetime
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'alignment'
sources = {}


def read(path):
    path = Path(path)
    data = path.read_bytes()
    sources[str(path.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
    return data.decode()


def js(path):
    return json.loads(read(path))


def rows(path):
    return list(csv.DictReader(read(path).splitlines()))


def run():
    old = BASE / 'v6/outputs/full_data500_attempt0/multilayer_baseline/seed0'
    trained = BASE / 'v6/outputs/adequacy5000_attempt0/multilayer_baseline/seed0'
    state = js(trained / 'status.json')
    assert state['status'] == 'completed' and state['updates_completed'] == 5000
    updates = [json.loads(line) for folder in [old, trained]
               for line in read(folder / 'updates.jsonl').splitlines()]
    assert [r['step'] for r in updates] == list(range(1, 5001))
    clean = []
    for task in range(4):
        path = BASE / f'v6/outputs/adequacy5000_control_attempt0/multilayer_baseline/seed0/clean/task{task:02d}_clean/metadata.json'
        result = js(path)
        assert result['status'] == 'completed' and result['job_id'] == '6845044'
        assert result['reset_and_all_chunk_seeds_verified'] and not result['exceptions']
        clean.append({k: result[k] for k in ['case_id', 'success', 'steps', 'termination_reason']})
    points = rows(BASE / 'v6/figures/adequacy_validation_points.csv')
    for point in points:
        assert js(point['source'])['mean_action_loss'] == float(point['action_loss'])

    success = defaultdict(lambda: dict(successes=0, trials=0))
    control = rows(BASE / 'v10/evaluation/closedloop_by_case.csv')
    for row in control:
        assert row['status'] == 'completed'
        metadata = js(row['metadata'])
        assert metadata['status'] == 'completed'
        assert metadata['success'] == (row['success'] == 'True')
        assert metadata['checkpoint_sha256'] == row['checkpoint_sha256']
        key = row['model'] + ':' + row['suite']
        success[key]['trials'] += 1
        success[key]['successes'] += int(metadata['success'])
    assert len(control) == 120
    learning = {}
    for model, folder in [
        ('Theia_H8', BASE / 'v7/outputs/full_data2000_attempt0/warm_theia/seed0'),
        ('Theia_H17', BASE / 'v10/outputs/H17_full2000_attempt0/warm_theia/seed0'),
    ]:
        learning[model] = {str(step): js(folder / f'validation_{step:05d}.json') for step in [0, 1000, 2000]}
    svam = rows(BASE / 'v5/learning/svam_measured_points.csv')
    late = [r for r in svam if r['split'] == 'validation' and r['step'] in ['6000', '8000']]
    svam_success = defaultdict(lambda: dict(successes=0, trials=0))
    for row in rows(BASE / 'v5/svam_closedloop_ablation.csv'):
        key = ':'.join([row['mode'], row['condition'], row['suite']])
        svam_success[key]['trials'] += 1
        svam_success[key]['successes'] += int(row['success'])

    smoke = {}
    for mode in ['augmentation_only', 'teacher_anchored']:
        folder = BASE / 'v11/outputs/smoke16_attempt0' / mode / 'seed0'
        smoke[mode] = js(folder / 'status.json')
        assert smoke[mode]['status'] == 'completed' and smoke[mode]['updates_completed'] == 16
        assert js(folder / 'restore_loss_checks.json')['same_augmentation_and_all_losses']
    assert js(BASE / 'v11/outputs/smoke16_attempt0/augmentation_only/seed0/old_control_prefix.json')['exact_updates'] == 16
    result = dict(checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  activity='CPU evidence review only; no job submitted or rollout rerun',
                  scheduler_accounting={'6843048': ['COMPLETED', 6778, '0:0'],
                    '6845044': ['COMPLETED', 617, '0:0'], '6866481': ['COMPLETED', 2588, '0:0'],
                    '6867130': ['COMPLETED', 1695, '0:0'], '6867859': ['COMPLETED', 699, '0:0']},
                  scheduler_note='Live sacct verified all five; squeue returned no queued/running jobs for user.',
                  contiguous_committed_updates=5000, clean_metadata_verified=clean,
                  validation_5000=points,
                  last100_training_means={k: sum(r[k] for r in updates[-100:] if r[k] is not None) /
                    sum(r[k] is not None for r in updates[-100:]) for k in ['action_loss', 'video_loss']},
                  last100_measured_counts={k: sum(r[k] is not None for r in updates[-100:]) for k in ['action_loss', 'video_loss']},
                  latest_matched_Theia_success=dict(success), Theia_validation=learning,
                  svam_late_validation=late, svam_success=dict(svam_success),
                  v11_smoke=smoke, v11_full_training='not submitted', v11_rollouts='not run',
                  Theia_decision='Do not extend unchanged clean-only training; completed H17 did not improve OOD over H8.',
                  SVAM_decision='Hold expansion: distillation not demonstrably plateaued, but no net future-branch control benefit in limited paired tests.',
                  source_sha256=sources)
    report = '''# 最新训练与评测核对（2026-11-08）

本次只读取实际训练日志、验证JSON、逐例metadata与Slurm会计；没有提交训练或重跑评测。以下更新取代旧latest入口中“v10未运行”的历史快照；旧版本保留。

## 完成状态与成功率

|路线|实际训练|Clean|OOD|
|---|---:|---:|---:|
|v6 随机初始化多层动作头、无对齐|500→总5000，新增4500|0% (0/4)|该checkpoint未测|
|v7 保留C0动作初始化、匹配无对齐|2000|100% (10/10)|50% (15/30)|
|v7 Theia-H8|2000|90% (9/10)|53.3% (16/30)|
|v10 Theia-H17|2000|100% (10/10)|53.3% (16/30)|
|历史v5 S-VAM native|蒸馏8000 + 动作5000|100% (10/10)|50% (5/10)|
|历史v5 S-VAM同结构对照 native|动作5000|100% (10/10)|60% (6/10)|

5000步只指v6无对齐随机动作头基线，不能写成Theia/S-VAM均训练5000。v6 Theia随机头实际500步，新S-VAM随机头兼容分支只有64步smoke。v5历史S-VAM是另一套动作初始化/结构与开发案例；其10条OOD不能与Theia的30条直接排名。所有成绩是已暴露开发子集，不是完整LIBERO-Plus或新增正式结果。

5000训练6843048与后续clean6845044均COMPLETED、0:0；连续日志1–5000、精确恢复/推理检查通过。四条clean均520-step-limit，基础设施错误0。它只覆盖4个任务各1次，不是完整LIBERO-10。实际分配GPU时间6778+617秒。

## 实际loss曲线与端点

随机动作头验证动作FM：0步1.174689；500步0.334874；1000步0.403170；2000步0.250083；2500步0.295299；3500步0.177600；5000步0.134047。最后100更新平均训练action 0.154672、video 0.075556。后期仍改善而有波动，尚不能宣布收敛，但闭环0/4不足以支持给对齐分支盲目加预算。

![5000-step validation](v6/figures/adequacy_validation_loss.png)

[全部原始训练点与100步辅助均值](v6/figures/adequacy_training_loss.png)。固定验证20窗口/10episodes；连线不产生额外测量。

Theia-H17在0/1000/2000步，验证alignment (1−cosine)为0.993483/0.626078/0.523411；动作FM为0.00189449/0.00186357/0.00194460。中期动作改善未保持到终点；H8终点alignment 0.544714、动作0.00195108。不能将不同初始化的绝对动作loss当作公平比较，也不能把不同教师MSE与Theia cosine横向排名。

![Theia validation](v10/evaluation/figures/validation_loss_completed2000.png)

[Theia全部训练曲线](v10/evaluation/figures/training_loss_completed2000.png)。本轮没有记录video validation loss，不补造。

历史S-VAM seed0从6000→8000步，future语义验证MSE 0.262155→0.241483（−7.89%），几何0.464142→0.439794（−5.25%）。三seed后期语义改善5.18–9.12%、几何5.25–6.80%，无充分平台证据。8000是两个decoupler分支同时更新的优化器步数，不是动作续训步数。

![S-VAM measured curves](v5/figures/svam_learning_raw.png)

## 是否继续

**不延长现有clean-only Theia配方。** H17保持clean10/10，但全部30条OOD成功标签与H8完全相同；相对无对齐仅新增一个传感器成功，背景仍4/10。对齐能学会、动作确实改变，不足以构成可信的额外OOD收益。更直接的监督层没有给出增加原配方步数的依据。

**暂缓扩大S-VAM。** 不能声称8000步已经收敛；但旧20例闭环消融中native OOD5/10、repeat-predicted-current6/10、reverse-future-time7/10，同结构native6/10。本次有限测试未观察到未来分支净帮助，不等于未来表示完全无用。现有证据不足以自动启动长蒸馏或新随机头的大规模续训。

另一个已授权、独立的v11“冻结clean Theia目标监督增强H17”烟测6867859也已COMPLETED/0:0、699 GPU秒：两个16步分支完成，旧增强控制前16步精确复现，恢复与推理检查通过。它不是5000步续训；尚无2000步训练或新增rollout，不能给出新成功率。本次状态检查不自动提交该训练。若继续Theia路线，应先完成这一已固定的单假设成本/正确性准入，再决定有限pilot，不扩展多个因素。

发布C0见过libero_all；我们的后训练仅LIBERO-10。原v3/v4/v5正式与诊断证据、checkpoint及哈希保持不变。Slurm本次查询无排队或运行作业。逐源哈希、逐例核对与完整测量在同名JSON中。
'''
    for name in ['training_status_review_latest.md', 'training_status_review_latest.json']:
        path = BASE / name
        archive = BASE / name.replace('_latest', '_before_20261108')
        if path.exists() and not archive.exists():
            archive.write_bytes(path.read_bytes())
    for stem in ['training_status_review_20261108', 'training_status_review_latest']:
        (BASE / (stem + '.json')).write_text(json.dumps(result, indent=2) + '\n')
        (BASE / (stem + '.md')).write_text(report)
    print(json.dumps(dict(verified_sources=len(sources), updates=len(updates), clean_successes=sum(r['success'] for r in clean),
                         Theia_counts=dict(success), report=str(BASE / 'training_status_review_latest.md'))))


if __name__ == '__main__':
    run()
