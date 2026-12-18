"""CPU-only summary of both predeclared, actually admitted gradient endpoints."""
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import sys
from v25.common import sha, read

HERE = Path(__file__).resolve().parent


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert os.environ.get('SLURM_JOB_ID') and 'torch' not in sys.modules
    records, proofs, files = {}, {}, {}
    for step in [500, 5000]:
        proof = read(HERE/'evidence'/f'admission_{step:05d}.json')
        assert proof['passed'] and proof['step'] == step and proof['actual342_restore_and_nonmutation']
        path = HERE/'outputs'/f'step{step:05d}'/'raw.jsonl'
        assert sha(path) == proof['raw_sha256']
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows) == proof['pairs'] == 40
        assert len({r['sample'] for r in rows}) == proof['windows'] == 20
        assert all(r['checkpoint_step'] == step and r['native_action_has_no_direct_domain_loss_gradient']
                   and r['same_action_noise_and_time'] for r in rows)
        records[step], proofs[step], files[step] = rows, proof, path
    assert proofs[500]['plan_sha256'] == proofs[5000]['plan_sha256']
    for a, b in zip(records[500], records[5000]):
        for key in ['sample', 'validation_index', 'task_index', 'episode_index', 'domain',
                    'action_position_ids', 'current_RGB_sha256']:
            assert a[key] == b[key], key
    output = HERE/'evidence/checkpoint_pair00500_05000'
    output.mkdir(exist_ok=False)
    detailed, summary = [], []
    for domain in ['background', 'official_optical']:
        for group in ['all_policy', 'video', 'readers', 'action']:
            for step in [500, 5000]:
                part = [r for r in records[step] if r['domain'] == domain]
                assert len(part) == 20
                values = [r['parameter_gradient_statistics'][group]['vs_action_plus_video'] for r in part]
                summary.append(dict(domain=domain, group=group, checkpoint_step=step,
                    windows=20, episodes=len({r['episode_index'] for r in part}),
                    GRL_coefficient=part[0]['GRL_coefficient'],
                    median_weighted_auxiliary_norm=statistics.median(v['auxiliary_norm'] for v in values),
                    median_action_plus_video_norm=statistics.median(v['reference_norm'] for v in values),
                    median_ratio=statistics.median(v['ratio'] for v in values),
                    maximum_ratio=max(v['ratio'] for v in values),
                    windows_auxiliary_larger_than_reference=sum(v['ratio'] > 1 for v in values)))
                for row, value in zip(part, values):
                    detailed.append(dict(checkpoint_step=step, domain=domain, group=group,
                        sample=row['sample'], episode_index=row['episode_index'], **value))
    for name, rows in [('summary.csv', summary), ('all_paired_windows.csv', detailed)]:
        with (output/name).open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    result = dict(passed=True, state='completed_CPU_paired_gradient_endpoint_summary',
        checked_UTC=datetime.now(timezone.utc).isoformat(), CPU_job=os.environ['SLURM_JOB_ID'],
        source_sha256=sha(__file__), plan_sha256=proofs[500]['plan_sha256'],
        checkpoint_sha256={step: proof['checkpoint_sha256'] for step, proof in proofs.items()},
        raw_sha256={step: sha(path) for step, path in files.items()},
        summary=summary, new_training_updates=0, new_GPU_jobs=0, new_policy_rollouts=0,
        scope='Unclipped parameter-gradient L2 norms, before AdamW. Ratios do not measure optimizer-step '
              'influence or establish control benefit/causality. Same20 windows/10 held-out episodes '
              'and two fixed augmentation probes, not40 independent demonstrations.',
        goal_achieved=False)
    with (output/'admission.json').open('x') as stream:
        json.dump(result, stream, indent=2)
    text = ['# 固定系数下辅助梯度的变化：500与5000步', '', result['scope'], '',
            '两次GPU诊断均已完成并通过CPU终审；40对输入／标签／动作位置／当前RGB哈希逐一对应，原342参数未更新。', '',
            '| Probe | Policy group | Median ratio at500 | Median ratio at5000 |', '|---|---|---:|---:|']
    for domain in ['background', 'official_optical']:
        for group in ['all_policy', 'video', 'readers', 'action']:
            values = [next(r for r in summary if r['domain'] == domain and r['group'] == group
                           and r['checkpoint_step'] == step)['median_ratio'] for step in [500, 5000]]
            text.append('| '+domain+' | '+group+' | '+' | '.join(f'{v*100:.2f}%' for v in values)+' |')
    text += ['', '分母为相同窗口的动作加视频监督梯度，分子已包含实际GRL系数。GRL系数从约0.09866变为0.09999；不能把梯度比例的大幅变化简单视作系数变化。各自绝对norm的中位数和每个窗口原始值也保存；中位数的比例不等于比例的中位数。', '',
             '结论边界：早期梯度小并不保证后期仍小，不能据500步单点无限增加权重。两个端点在不同模型参数上测量，变化可能同时涉及辅助梯度增长和主目标梯度变化；尚未确定控制退化的原因。直接动作参数的辅助梯度仍为零，辅助目标通过实际使用的视频／reader表示起作用。', '',
             '本次只整理既有诊断，不启动新方法、改权重、改学习率或补跑控制案例。待两组固定闭环评测完成后再决定后续实验。']
    with (output/'report.md').open('x') as stream:
        stream.write('\n'.join(text)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'summary'}, indent=2))


if __name__ == '__main__':
    main()
