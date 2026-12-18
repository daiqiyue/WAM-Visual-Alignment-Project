"""CPU report of the complete fixed endpoint; no model calls or selection.

Requires all 140 independently checked candidate trials. Partial matrices are
never promoted to overall success rates. Historical control rows retain their
original provenance rather than being counted as newly executed rollouts.
"""

from datetime import datetime, timezone
import os
from pathlib import Path

from .common import BASE, done, read, sha, write


GROUPS = ('Clean', 'Light Conditions', 'Background Textures', 'Sensor Noise', 'OOD')
LABELS = {'Clean': 'Clean', 'Light Conditions': 'Lighting',
          'Background Textures': 'Background', 'Sensor Noise': 'Sensor', 'OOD': 'OOD total'}
CONTROL, CANDIDATE = 'contact_native_15k', 'joint_current_kv'


def verify_counts(result):
    rows = result['rows']
    assert result['new_scored_rollouts'] == result['baseline_rollouts_reused'] == 140
    assert len(rows) == len({(r['arm'], r['case_id']) for r in rows}) == 280
    for group in GROUPS:
        selected = [r for r in rows if (r['suite'] == 'plus' if group == 'OOD'
                                       else r['category'] == group)]
        expected = 20 if group == 'Clean' else 120 if group == 'OOD' else 40
        by_arm = {a: {r['case_id']: r for r in selected if r['arm'] == a}
                  for a in (CONTROL, CANDIDATE)}
        assert by_arm[CONTROL].keys() == by_arm[CANDIDATE].keys()
        assert all(len(x) == expected for x in by_arm.values())
        metric = result['metrics'][group]
        assert metric['cases'] == expected
        assert metric['successes'] == {a: sum(r['success'] for r in x.values())
                                       for a, x in by_arm.items()}
        wins = sorted(k for k in by_arm[CONTROL]
                      if by_arm[CANDIDATE][k]['success'] and not by_arm[CONTROL][k]['success'])
        losses = sorted(k for k in by_arm[CONTROL]
                        if by_arm[CONTROL][k]['success'] and not by_arm[CANDIDATE][k]['success'])
        assert metric['wins'] == wins and metric['losses'] == losses
        assert abs(metric['net_percentage_points'] - 100*(len(wins)-len(losses))/expected) < 1e-9
        parent = result['versus_parent'][group]
        assert parent['cases'] == expected
        assert parent['successes'][CANDIDATE] == metric['successes'][CANDIDATE]


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    from .segments import checked
    plan = checked()
    verified = read(BASE/'training_verified.json')
    done(verified['audit_job'])
    assert verified['completed'] and verified['plan'] == plan['identity_sha256']
    assert verified['result']['step'] == 15000
    assert verified['result']['newly_retained_updates_including_qualification'] == 5000
    serialized = read(BASE/'final_state_verified.json')
    done(serialized['cpu_job'])
    assert serialized['checkpoint'] == verified['result']['checkpoint']
    assert serialized['full_state_sha256_exact'] and serialized['optimizer_moments_finite_fp32']
    assert serialized['optimizer_state_entries'] == 336
    assert serialized['optimizer_step_min'] == serialized['optimizer_step_max'] == 15000
    evaluation = read(BASE/'development/plan.json')
    result = read(BASE/'development/summary.json')
    assert result['plan'] == evaluation['identity_sha256']
    assert evaluation['point']['receipt'] == verified['result']['checkpoint']
    for path, value in result['proof_sources'].items():
        assert sha(path) == value, path
    verify_counts(result)
    latest = read(BASE/'learning_review/LATEST.json')
    # The final review has its own afterok dependency on the actual endpoint.
    learning_path = Path(latest['path'])
    learning = read(learning_path/'summary.json')
    assert sha(learning_path/'summary.json') == latest['summary_sha256']
    assert learning['logged_full_5000_update_sequence_complete']
    assert learning['latest_logged_candidate_step'] == 15000
    assert learning['missing_validation_steps'] == []
    out = BASE/'results_review'/('CPU_'+os.environ['SLURM_JOB_ID'])
    out.mkdir(parents=True)
    captured = {}
    for path in (BASE/'development/summary.json', BASE/'development/plan.json',
                 BASE/'training_verified.json', learning_path/'summary.json',
                 learning_path/'training_costs.json', BASE/'final_state_verified.json',
                 Path(__file__), BASE/'RESULTS_CPU.sbatch'):
        destination = out/(str(len(captured))+'_'+path.name)
        destination.write_bytes(path.read_bytes())
        captured[str(path)] = dict(snapshot=str(destination), sha256=sha(destination))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(GROUPS))
    for offset, name, label, color in (
        (-.25, 'parent_v184', 'Common start (10k)', '#bbbbbb'),
        (0, CONTROL, 'No added K/V loss (15k)', '#737373'),
        (.25, CANDIDATE, 'Current K/V alignment (15k)', '#3879bb')):
        values = []
        for group in GROUPS:
            m = result['versus_parent' if name == 'parent_v184' else 'metrics'][group]
            values.append(100*m['successes'][name]/m['cases'])
        bars = ax.bar(x+offset, values, width=.24, color=color, label=label)
        ax.bar_label(bars, labels=[f'{v:.1f}' for v in values], fontsize=8, padding=2)
    ax.set(xticks=x, xticklabels=[LABELS[g] for g in GROUPS], ylim=(0, 112),
           ylabel='Success rate (%)', title='Fixed development subset · one training seed')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.13), ncol=3, frameon=False, fontsize=8)
    fig.tight_layout()
    for suffix in ('png', 'svg'):
        fig.savefig(out/('success_rates.'+suffix), dpi=180, bbox_inches='tight')
    plt.close(fig)
    lines = ['# 原生784-token：当前空间K/V对齐配对实验', '',
             '新增5000次动作更新、完整checkpoint保存恢复与CPU审核已完成。以下是固定15k终点、单训练seed、已暴露开发子集，不能称为未见正式测试或完整LIBERO-Plus。', '',
             '| 场景 | 共同起点10k | 无新增K/V损失15k | 当前K/V对齐15k | 对匹配对照净差 |',
             '|---|---:|---:|---:|---:|']
    for group in GROUPS:
        m, p = result['metrics'][group], result['versus_parent'][group]
        n = m['cases']
        def cell(value):
            return f'{100*value/n:.1f}% ({value}/{n})'
        lines.append(f"| {LABELS[group]} | {cell(p['successes']['parent_v184'])} | "
                     f"{cell(m['successes'][CONTROL])} | {cell(m['successes'][CANDIDATE])} | "
                     f"{m['net_percentage_points']:+.2f} pp |")
    lines += ['', '对照的140条旧有效结果按冻结协议复用；候选140条为本轮新增。共同起点20/20 clean、72/120 Plus；匹配15k对照20/20、66/120。历史最好开发参考73/120不与本次合并，不当作独立重复或新seed。', '',
              '## 逐案例配对', '']
    for name, source in (('对匹配15k对照', 'metrics'), ('对共同10k起点', 'versus_parent')):
        m = result[source]['OOD']
        lines += [f"{name}：新增成功{len(m['wins'])}例、失去成功{len(m['losses'])}例，净变化{m['net_percentage_points']:+.2f} pp。",
                  '新增成功：'+(', '.join(m['wins']) or '无')+'。',
                  '失去成功：'+(', '.join(m['losses']) or '无')+'。', '']
    lines += ['## 训练与解释边界', '',
              '仅clean LIBERO-10训练，308条训练episodes、4880不同窗口；发布C0曾见libero_all。共同v18410k权重及完整AdamW独立出发，样本/噪声/5000更新预算匹配。对照复用已验明等价的既有训练，不是新seed。', '',
              '保留原生784-token和已有动作DiT，只训练视频LoRA、桥接器和动作Q/V LoRA，共8,160,256参数；不是从头训练完整action head。新辅助项使用冻结V-JEPA2的过去/当前clean片段空间关系，权重0.001。真实未来仅在原生视频训练loss出现，教师和真实未来目标不进入执行策略。', '',
              '辅助loss变化不能当作控制收益；本轮开发结果不足以证明普遍OOD鲁棒性。必须同时看相对匹配对照、共同起点的逐例得失；一个seed不能代替多seed验证。', '',
              '[成功率图](success_rates.png) · [原始逐例CSV](../../development/paired_rollouts.csv) · '+
              f'[完整训练曲线](../../learning_review/{learning_path.name}/learning_progress.md) · '+
              '[精确方法范围](../../method_fidelity.md)。', '']
    (out/'findings.md').write_text('\n'.join(lines))
    receipt = dict(cpu_job=os.environ['SLURM_JOB_ID'], utc=datetime.now(timezone.utc).isoformat(),
                   status='completed_report_of_all_fixed140_verified_trials', directory=str(out),
                   inputs=captured, new_rollouts_by_analysis=0, new_optimizer_updates=0,
                   metrics=result['metrics'], versus_parent=result['versus_parent'])
    write(out/'receipt.json', receipt)
    write(BASE/'results_review/LATEST.json', receipt)
    (BASE/'current_result.md').write_text(f'[本轮已完成结果与配对分析](results_review/{out.name}/findings.md)\n')
    print('FIXED140_RESULTS_REPORT_COMPLETED', str(out), flush=True)


if __name__ == '__main__':
    main()
