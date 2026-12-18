"""Summarize admitted old diagnostics on CPU; never run model forwards."""
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / 'alignment/v30'


def main():
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    sources = {}

    def read_json(relative):
        path = ROOT / relative
        raw = path.read_bytes()
        sources[relative] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    rows = []
    for phase in ['historical', 'balanced']:
        base = f'alignment/v23/diagnostics/gradient_contract/outputs/{phase}/attempt0'
        admission = read_json(f'{base}/admission.json')
        assert admission['passed'] and admission['optimizer_updates'] == 0
        assert admission['new_policy_rollouts'] == 0
        for proof in admission['proofs'].values():
            assert proof['all336_parameters_exact']
            assert proof['all_frozen_and_trainable_parameter_id_versions_unchanged']
            assert proof['all_modes_hooks_RNG_restored']
        relative = f'{base}/parameter_summary.csv'
        raw = (ROOT / relative).read_bytes()
        sources[relative] = hashlib.sha256(raw).hexdigest()
        rows.extend(csv.DictReader(raw.decode().splitlines()))
    pairs = {'v21_uniform': 'uniform', 'v22_global': 'global',
             'v23_balanced': 'time_balanced'}
    selected = [r for r in rows if r['model'] in pairs
                and r['formulation'] == pairs[r['model']]
                and r['parameter_group'] == 'shared_representation'
                and r['reference'] == 'action_plus_available_video']
    assert len(rows) == 300 and len(selected) == 6
    assert all(int(r['windows']) == 10 for r in selected)

    endpoints = {}
    for step in [500, 5000]:
        relative = f'alignment/v25/gradient_audit1/evidence/admission_{step:05d}.json'
        item = read_json(relative)
        assert item['passed'] and item['step'] == step
        assert item['actual342_restore_and_nonmutation']
        assert item['new_training_updates'] == item['new_rollouts'] == 0
        endpoints[str(step)] = item
    paired = read_json('alignment/v25/gradient_audit1/evidence/checkpoint_pair00500_05000/admission.json')
    assert paired['passed'] and paired['new_training_updates'] == 0
    assert paired['new_GPU_jobs'] == paired['new_policy_rollouts'] == 0
    sources[str(Path(__file__).relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result = dict(
        state='completed_CPU_reuse_of_admitted_existing_diagnostics', checked_UTC=stamp,
        selection='All three trained Memory formulations in existing comparison; both fixed DANN endpoints; no new model/data selection.',
        v23_all_original_summary_rows=300, v23_actual_trained_formulations=selected,
        v25_all_original_endpoint_rows={step: item['summary'] for step, item in endpoints.items()},
        source_sha256=sources, new_GPU_jobs=0, new_training_updates=0,
        new_model_forwards=0, new_policy_rollouts=0,
        sampled_action_gradient_cosine='not measured by these Memory/DANN diagnostics',
        decision='Do not repeat generic conflict audit or start PCGrad. Await unchanged v30 fixed5000 and locked40 control outcomes before considering a distinct sampled-action-specific probe.',
        limits='Unclipped pre-AdamW local gradients, not effective optimizer steps or control causality. Objectives/checkpoints differ from v29/v30; old numerical values cannot be transferred.',
        goal_achieved=False,
    )
    evidence = HERE / 'evidence' / f'existing_gradient_evidence_{stamp}.json'
    with evidence.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    lines = [
        '# 已有梯度审计复用：不新增 GPU 诊断', '',
        f'CPU整理时间：{stamp}。读取已有原始CSV、两端点终审与无更新证明，未运行模型前向、训练或rollout；来源哈希保存在 `{evidence.relative_to(ROOT)}`。', '',
        '原v23五模型、三公式的300行汇总仍全部保留。下表只复述已经训练的三个Memory设置及各自实际训练公式；每个分支10个固定训练窗口。主参照为半clean/半aug动作FM加可用视频FM，参数组为video LoRA与readers合并的共享表示。', '',
        '| 已训练设置 | 输入分支 | cosine中位数 | 负dot窗口 | 辅助/主梯度范数中位数 |',
        '|---|---|---:|---:|---:|',
    ]
    for r in selected:
        lines.append(f"| {r['model']} / {r['formulation']} | {r['augmentation_branch']} | {float(r['median_cosine']):+.6f} | {r['negative_dot_windows']}/10 | {100*float(r['median_auxiliary_to_reference_ratio']):.4f}% |")
    lines += ['', '背景方向近正交，光学轻度负相关；这些实测不支持把普遍严重梯度冲突当作已确定的控制瓶颈，也不据此启动PCGrad。原始所有窗口、反事实公式和零范数定义仍由旧协议保存。', '',
              'v25 DANN的500与5,000步也已测完，并非README历史快照中的“终点未运行”。以下是同20个独立验证窗口/10个episode、两个固定扰动探针；每端点40对不是40个独立示范。', '',
              '| Probe | Video辅助/(动作+视频)范数：500步 | 5,000步 | 5,000步cosine |',
              '|---|---:|---:|---:|']
    for domain in ['background', 'official_optical']:
        values = [next(r for r in endpoints[str(step)]['summary']
                       if r['domain'] == domain and r['group'] == 'video'
                       and r['reference'] == 'vs_action_plus_video') for step in [500, 5000]]
        lines.append(f"| {domain} | {100*values[0]['median_ratio']:.3f}% | {100*values[1]['median_ratio']:.3f}% | {values[1]['median_cosine']:+.6f} |")
    lines += ['', '已有DANN结果说明辅助/主梯度比例会随训练变化，不能因早期小就无限增大权重。cosine为clip和AdamW之前的局部统计；两端点参数不同，既不是优化器实际步的归因，也不是控制退化的因果证明。', '',
              '这些是Memory或域判别目标，不能用其数字替代v29/v30采样动作目标的方向测量。当前不新增通用诊断，不修改v30的教师、动作头、层、学习率、λ、精度或数据；先完成既定5,000步及40个开发闭环案例，再根据真实控制结果判断是否存在值得补测的具体缺口。', '',
              '旧证据入口：`alignment/v23/diagnostics/gradient_contract/combined_findings.md`；`alignment/v25/gradient_audit1/evidence/checkpoint_pair00500_05000/report.md`。本次不重复计费旧GPU耗时，不产生新成功率。v3正式3278与预留140均未运行或改写，目标仍未达到。', '']
    report = HERE / 'existing_gradient_evidence_review.md'
    with report.open('x') as stream:
        stream.write('\n'.join(lines))
    print(json.dumps(dict(evidence=str(evidence), report=str(report), selected_rows=len(selected), new_GPU_jobs=0)))


if __name__ == '__main__':
    main()
