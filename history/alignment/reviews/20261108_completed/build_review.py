"""CPU-only completed-evidence review. Does not train or rerun a rollout."""
import csv
import datetime as dt
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'alignment'
OUT = Path(__file__).resolve().parent
ASSETS = Path('/path/to/shared/assets/cosmos_visual_alignment/analysis_exports/reviews/20261108_completed')
sources = {}


def read(path):
    path = Path(path)
    raw = path.read_bytes()
    sources[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
    return raw.decode()


def js(path):
    return json.loads(read(path))


def rows(path):
    return list(csv.DictReader(read(path).splitlines()))


def run():
    accounting = list(csv.DictReader(read(OUT / 'scheduler_accounting.txt').splitlines(), delimiter='|'))
    accounting = {r['JobID']: r for r in accounting if '.' not in r['JobID']}
    for job in ['6843048', '6845044', '6868084', '6868936', '6869480']:
        assert accounting[job]['State'] == 'COMPLETED' and accounting[job]['ExitCode'] == '0:0'
    old = BASE / 'v6/outputs/full_data500_attempt0/multilayer_baseline/seed0'
    new = BASE / 'v6/outputs/adequacy5000_attempt0/multilayer_baseline/seed0'
    status = js(new / 'status.json')
    assert status['status'] == 'completed' and status['updates_completed'] == 5000
    assert status['resume_test']['passed'] and status['inference_test']['exact_repeat']
    updates = [json.loads(line) for folder in [old, new] for line in read(folder / 'updates.jsonl').splitlines()]
    assert [r['step'] for r in updates] == list(range(1, 5001))
    clean = []
    for task in range(4):
        m = js(BASE / f'v6/outputs/adequacy5000_control_attempt0/multilayer_baseline/seed0/clean/task{task:02d}_clean/metadata.json')
        assert m['status'] == 'completed' and not m['exceptions'] and m['reset_and_all_chunk_seeds_verified']
        clean.append({k: m[k] for k in ['case_id', 'success', 'steps', 'termination_reason']})
    points = rows(BASE / 'v6/figures/adequacy_validation_points.csv')
    for r in points:
        assert js(r['source'])['mean_action_loss'] == float(r['action_loss'])
    learning = js(BASE / 'v11/evaluation/evidence/learning_progress.json')['validation_points']
    for r in learning:
        original = js(r['source'])
        assert original['mean_action_loss'] == r['action_loss']
        assert original['mean_augmented_action_loss'] == r['augmented_action_loss']
    results = rows(BASE / 'v11/evaluation/closedloop_by_case.csv')
    assert len(results) == 120
    rates = defaultdict(lambda: dict(successes=0, trials=0))
    for r in results:
        m = js(r['metadata'])
        assert r['status'] == m['status'] == 'completed'
        assert m['success'] == (r['success'] == 'True')
        assert m['checkpoint_sha256'] == r['checkpoint_sha256']
        assert r['reset_cache_RNG_actions_verified'] == 'True'
        key = r['model'] + ':' + r['suite']
        rates[key]['trials'] += 1
        rates[key]['successes'] += int(m['success'])
    readout = js(BASE / 'v11/readout_retry/outputs/fixed0_1000_2000_attempt1/status.json')
    assert readout['status'] == 'completed' and readout['original_aggregates_reproduced']
    assert readout['completed_stages'] == [0, 1000, 2000]
    svam = rows(BASE / 'v5/learning/svam_measured_points.csv')
    svam_control = js(BASE / 'v5/closedloop_summary.json')
    late = [r for r in svam if r['split'] == 'validation' and r['step'] in ['6000', '8000']]
    means = {key: sum(r[key] for r in updates[-100:] if r[key] is not None) / sum(r[key] is not None for r in updates[-100:])
             for key in ['action_loss', 'video_loss']}
    result = dict(checked_UTC=dt.datetime.now(dt.timezone.utc).isoformat(),
                  activity='CPU analysis only; no new training or rollout', accounting=accounting,
                  contiguous_updates=5000, scratch_clean=clean, scratch_validation=points,
                  scratch_last100_training_means=means, latest_Theia_validation=learning,
                  latest_matched_success_rates=dict(rates), SVAM_late_validation=late,
                  SVAM_control=svam_control['models'], corrected_readout=readout,
                  v10_v11_GPU_seconds=sum(int(accounting[j]['ElapsedRaw']) for j in
                      ['6866335', '6866481', '6867130', '6867859', '6868084', '6868936', '6868944', '6869480']),
                  source_sha256=sources)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.3))
    teacher = sorted([r for r in learning if r['model'] == 'Clean Theia target'], key=lambda r: r['step'])
    axes[0, 0].plot([r['step'] for r in teacher], [r['auxiliary_loss'] for r in teacher], 'o-', color='#9b59b6', label='Augmented student')
    axes[0, 0].plot([r['step'] for r in teacher], [r['clean_alignment_loss'] for r in teacher], 's--', color='#587ca8', label='Clean student (readout)')
    axes[0, 0].set(title='Theia v11: validation alignment', ylabel='1 - cosine (lower is better)')
    axes[0, 0].legend()
    for model, label, color in [('Augmentation only', 'Augmentation only', '#888888'), ('Self-consistency', 'Self-consistency', '#258a65'), ('Clean Theia target', 'Theia v11', '#9b59b6')]:
        group = sorted([r for r in learning if r['model'] == model], key=lambda r: r['step'])
        axes[0, 1].plot([r['step'] for r in group], [r['action_loss'] for r in group], 'o-', color=color, label=label)
    axes[0, 1].set(title='Theia v11: clean validation action loss', ylabel='Action flow-matching loss')
    axes[0, 1].legend(fontsize=9)
    for ax, branch in zip(axes[1], ['semantic', 'geometry']):
        for split, label, style in [('train', 'Fixed train probes', 's--'), ('validation', 'Validation', 'o-')]:
            group = sorted([r for r in svam if r['seed'] == '0' and r['split'] == split], key=lambda r: int(r['step']))
            ax.plot([int(r['step']) for r in group], [float(r[branch + '_future_mse']) for r in group], style, markersize=3, label=label)
        ref = next(r for r in svam if r['seed'] == '0' and r['split'] == 'validation')
        ax.axhline(float(ref[branch + '_repeat_current_mse']), color='#777777', linestyle=':', label='Repeat current teacher')
        ax.set(title=f'S-VAM: future {branch}, seed 0', ylabel='Future target MSE')
        ax.legend(fontsize=9)
    for ax in axes.flat:
        ax.set_xlabel('Optimizer updates')
        ax.grid(alpha=.2)
    fig.suptitle('Measured loss curves: Theia and S-VAM use different targets', fontsize=14)
    fig.text(.5, .012, 'Markers are measured points; lines add no measurements. No video-validation loss was recorded.', ha='center', fontsize=9)
    fig.tight_layout(rect=[0, .035, 1, .96])
    for suffix in ['png', 'pdf']:
        target = ASSETS / f'alignment_loss_curves.{suffix}'
        fig.savefig(target, dpi=170)
        alias = OUT / target.name
        if not alias.exists():
            alias.symlink_to(target)
    plt.close(fig)
    report = '''# 最新完成核对：5000步、clean与Theia/S-VAM（2026-11-08）

本次读取原始日志、逐例metadata与实时Slurm会计；没有提交训练、补跑或重跑rollout。旧latest快照已另存；v3/v4/v5和各阶段锁定结果不改写。

|路线|实际更新|Clean|OOD|
|---|---:|---:|---:|
|v6 随机动作头无对齐基线|500→总5000（续4500）|0%（0/4）|此checkpoint未测|
|v10 Theia-H17，无增强|2000|100%（10/10）|53.3%（16/30）|
|v8 同增强无对齐|2000|90%（9/10）|56.7%（17/30）|
|v8 同增强自一致性|2000|90%（9/10）|63.3%（19/30）|
|v11 Theia，clean教师→增强H17|2000|90%（9/10）|60%（18/30）|
|历史v5 S-VAM native|蒸馏8000；动作5000|100%（10/10）|50%（5/10）|
|历史v5 S-VAM同结构native对照|动作5000|100%（10/10）|60%（6/10）|

5000步续训6843048、后续clean6845044均COMPLETED/0:0。训练1–5000连续，精确恢复和重复采样检查通过；4条clean均真实520-step-limit，0基础设施错误。只测4任务各1次。这里不是Theia或S-VAM均完成5000：v6随机头Theia仅500步，新S-VAM兼容分支仅64步smoke；上述历史S-VAM是另一套已完成实验。Theia最新2000训练6868084与40例评测6868936均COMPLETED/0:0。历史S-VAM与新Theia案例/结构不同，不可按表中绝对OOD直接排名。所有新对照是已暴露开发子集，并非完整LIBERO-Plus或新增正式结果。

## 最新loss

随机头验证action FM：0步1.174689，500步0.334874，1000步0.403170，2000步0.250083，2500步0.295299，3500步0.177600，5000步0.134047。最后100次更新平均训练action0.154672、video0.075556（video仅97个实际记录，不将缺失值填0）。后期有改善但有波动，不能宣布收敛；离线改善未转化为这4例clean成功。

![5000-step baseline validation](/path/to/Conv_AI/alignment/v6/figures/adequacy_validation_loss.png)

Theia v11在0/1000/2000步：验证alignment 1−cos=0.993198/0.631079/0.541103；clean action FM=0.00189449/0.00348304/0.00329536；aug action FM=0.07706744/0.03811608/0.02931073。终点clean/aug动作loss比同增强无对齐分别高2.16%/0.61%，无离线优势；目标拟合进展不等于闭环收益。

历史S-VAM seed0，6000→8000：future语义验证MSE0.262155→0.241483（下降7.89%），几何0.464142→0.439794（下降5.25%）。三seed分别下降5.18–9.12%和5.25–6.80%，没有充分平台期证据。8000为语义/几何同时更新的蒸馏优化器步数，区别于动作5000。图中train为固定训练probe，所有原始点保留，不冒充逐步loss或独立示范。

![Theia and S-VAM measured losses](/path/to/Conv_AI/alignment/reviews/20261108_completed/alignment_loss_curves.png)

原始训练曲线：[5000步action/video](/path/to/Conv_AI/alignment/v6/figures/adequacy_training_loss.png)、[Theia action/video/alignment](/path/to/Conv_AI/alignment/v11/evaluation/figures/training_completed2000.png)、[S-VAM逐步蒸馏目标](/path/to/Conv_AI/alignment/v5/figures/svam_training_objective_raw.png)。未记录的视频验证loss仍为unavailable。不同教师loss与不同初始化的绝对动作loss不能横向排名。

## 分支决定

**不延长当前Theia配方。** 最新18/30相对同增强无对齐17/30仅多一个光照成功，该成功也已出现在自一致性19/30中；背景5/10、传感器4/10的逐例标签与无对齐完全相同。既无稳定额外OOD证据，也未接近自身clean9/10；不能因alignment下降就继续加步数。H17无增强也与旧H8的30条OOD标签完全相同。

**暂缓扩大S-VAM与新随机动作头分支。** 不把8000步写成已收敛；但旧闭环native5/10、重复预测当前6/10、倒序未来7/10，同结构native6/10，未观察到原未来分支净收益。小样本不证明未来表示无用，却不足以支持自动50k蒸馏或把新随机头Theia/S-VAM扩到大训练。当前优先保留“目标学习成功、控制转化有限”的结论；本轮没有新的长训练启动。

## 补测修复及费用

Theia时间/视角分项补测重试6869480已COMPLETED/0:0，349GPU秒，0/1000/2000全部20固定窗口的原验证aggregate复现通过。先前失败6868944的408秒、源码与错误证据保留；错误仅在新诊断的虚拟验证索引，不影响原训练/40条闭环。它是诊断修复，不是方法贡献。具体分项见[readout](/path/to/Conv_AI/alignment/v11/readout_retry/outputs/fixed0_1000_2000_attempt1/readout.md)。

v10+v11此cohort实际11737 GPU秒（3.2603小时），含失败与修复；不是整个项目总费用。历史Theia缓存生成独立成本unavailable；v11复用既有缓存，不能将其称为免费冷教师提取。模型/资产在team共享存储，代码/日志/报告在personal。实时队列无本用户排队或运行作业。C0见过libero_all，后训练仅LIBERO-10。
'''
    (OUT / 'review.json').write_text(json.dumps(result, indent=2) + '\n')
    (OUT / 'review.md').write_text(report)
    for suffix in ['md', 'json']:
        path = BASE / f'training_status_review_latest.{suffix}'
        archive = OUT / f'previous_latest.{suffix}'
        if path.exists() and not archive.exists():
            archive.write_bytes(path.read_bytes())
        path.write_bytes((OUT / f'review.{suffix}').read_bytes())
    print(json.dumps({'verified_sources': len(sources), 'updates': len(updates), 'rates': dict(rates),
                      'GPU_seconds_v10_v11': result['v10_v11_GPU_seconds'], 'report': str(OUT / 'review.md')}))


if __name__ == '__main__':
    run()
