"""CPU-only same-budget fitting comparison, gated on actual endpoint verification."""
from pathlib import Path
import json
import os
from v33.common import ROOT, now, sha, write

BASE = ROOT / 'alignment/v38'


def main():
    proof = json.loads((BASE / 'endpoint_20000_verified.json').read_text())
    assert proof['status'] == 'completed' and proof['target'] == 20000
    assert proof['optimizer_RNG_next_update_exact'] and proof['physical_inference_repeat_exact']
    folder = Path(proof['checkpoint']).parent
    reference_proof = json.loads((ROOT / 'alignment/v37/endpoint_20000_verified.json').read_text())
    assert reference_proof['status'] == 'completed'
    reference = Path(reference_proof['checkpoint']).parent
    files = [folder / 'validation_15000.json', folder / 'validation_20000.json', reference / 'validation_20000.json']
    first, last, control = [json.loads(path.read_text()) for path in files]
    assert all(value['episodes'] == 71 and value['windows'] == 142 for value in [first, last, control])
    assert [r['sample'] for r in first['samples']] == [r['sample'] for r in last['samples']] == [r['sample'] for r in control['samples']]
    grouped = {}
    for a, b, c in zip(first['samples'], last['samples'], control['samples']):
        grouped.setdefault(a['sample'].split(':')[0], []).append((b['action_loss'] - a['action_loss'], b['action_loss'] - c['action_loss']))
    late = [sum(row[0] for row in values) / len(values) for values in grouped.values()]
    matched = [sum(row[1] for row in values) / len(values) for values in grouped.values()]
    value = dict(status='completed_actual_checkpoint_CPU_verified', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
        endpoint_proof_sha256=sha(BASE / 'endpoint_20000_verified.json'), checkpoint=proof['checkpoint'], checkpoint_sha256=proof['checkpoint_sha256'],
        action_FM_15k=first['mean_action_loss'], action_FM_20k=last['mean_action_loss'], control20k_action_FM=control['mean_action_loss'],
        relative15k_to20k_percent=100 * (last['mean_action_loss'] / first['mean_action_loss'] - 1),
        relative_to_matched20k_control_percent=100 * (last['mean_action_loss'] / control['mean_action_loss'] - 1),
        episodes_late_lower=sum(v < 0 for v in late), episodes_late_higher=sum(v > 0 for v in late),
        episodes_below_control=sum(v < 0 for v in matched), episodes_above_control=sum(v > 0 for v in matched),
        teacher_cosine_loss20k=last['mean_alignment_loss'], sources={str(path): sha(path) for path in files},
        validation_episodes=71, validation_windows=142, new_rollouts=0, no_Plus_outcomes_read=True,
        inference='Fitting progress does not prove convergence or control robustness. Theia is not better than the matched20k control in mean action FM.')
    path = BASE / 'matched20000_review.json'; assert not path.exists(); write(path, value)
    (BASE / 'matched20000_findings.md').write_text(
        '# 匹配完整随机动作头：20k实际训练已核验\n\n'
        f"142窗FM Theia {last['mean_action_loss']:.9f}，无对齐 {control['mean_action_loss']:.9f}（Theia高{value['relative_to_matched20k_control_percent']:.3f}%）；"
        f"{value['episodes_below_control']}/71 episodes更低、{value['episodes_above_control']}更高。\n\n"
        f"自身15k→20k低{abs(value['relative15k_to20k_percent']):.3f}%，{value['episodes_late_lower']}/71 episodes降低、{value['episodes_late_higher']}升高。辅助cosine loss {last['mean_alignment_loss']:.6f}。\n\n"
        '参数/optimizer/RNG/原生采样实际核验通过，独立C0初始化保持，posttraining仅308 clean LIBERO10 episodes，71episode-level validation；发布C0见过libero_all。\n\n'
        '这份报告只读clean验证，没有新Plus成绩。训练充分性仍未证明；是否原配置延长50k需独立审阅，不用不等训练预算说alignment收益。\n\n'
        '[完整实际20k学习曲线](learning_at20000/curves.png) · [配对数字与来源](matched20000_review.json)。\n')


if __name__ == '__main__':
    main()
