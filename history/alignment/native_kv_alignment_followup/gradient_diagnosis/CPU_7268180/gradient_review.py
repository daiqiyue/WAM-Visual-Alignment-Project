"""CPU review of all fixed read-only measurements, with no model operations."""

from argparse import ArgumentParser
import csv
from datetime import datetime, timezone
import math
import os
from pathlib import Path
from statistics import mean, median

from .common import BASE, ROOT, digest, done, read, sha, write

OUT = BASE/'gradient_diagnosis'
GROUPS = ('video_lora', 'bridge', 'action_query_lora', 'action_value_lora', 'all_trainables')
RAW = ('main_squared', 'auxiliary_squared', 'dot', 'main_metric_squared',
       'auxiliary_metric_squared', 'metric_dot')


def verify_geometry(row):
    assert all(isinstance(row[k], (int, float)) and math.isfinite(row[k]) for k in RAW)
    for prefix, main, aux, dot in (
        ('euclidean', row['main_squared'], row['auxiliary_squared'], row['dot']),
        ('diagonal_moment_metric', row['main_metric_squared'],
         row['auxiliary_metric_squared'], row['metric_dot'])):
        assert main >= 0 and aux >= 0
        expected = dot/math.sqrt(main*aux) if main > 0 and aux > 0 else None
        actual = row[prefix+'_cosine']
        if expected is None:
            assert actual is None and dot == 0
        else:
            assert abs(expected) <= 1+1e-8
            assert math.isfinite(actual) and math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-10)
        expected = math.sqrt(aux/main) if main > 0 else None
        actual = row[prefix+'_auxiliary_to_main_norm']
        assert actual is None if expected is None else (
            actual is not None and math.isfinite(actual) and math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-10))


def self_test():
    row = dict(main_squared=2., auxiliary_squared=2., dot=0., main_metric_squared=4.,
               auxiliary_metric_squared=4., metric_dot=2., euclidean_cosine=0.,
               euclidean_auxiliary_to_main_norm=1., diagonal_moment_metric_cosine=.5,
               diagonal_moment_metric_auxiliary_to_main_norm=1.)
    verify_geometry(row)
    rejected = []
    for name, changes in (
        ('wrong_cosine', {'diagonal_moment_metric_cosine': -.5}),
        ('wrong_norm_ratio', {'euclidean_auxiliary_to_main_norm': 2.}),
        ('violated_Cauchy_Schwarz', {'dot': 3., 'euclidean_cosine': 1.5}),
        ('nonfinite_scalar', {'metric_dot': float('nan')})):
        bad = dict(row, **changes)
        try:
            verify_geometry(bad)
        except AssertionError:
            rejected.append(name)
        else:
            raise AssertionError(name+' accepted')
    zero = {k: 0. for k in RAW}
    for prefix in ('euclidean', 'diagonal_moment_metric'):
        zero[prefix+'_cosine'] = zero[prefix+'_auxiliary_to_main_norm'] = None
    verify_geometry(zero)
    summary = summarize(x for x in (1., 2., None))
    assert summary['total'] == 3 and summary['available'] == 2
    assert summary['mean'] == summary['median'] == 1.5
    unavailable = summarize(iter((None, None)))
    assert unavailable['total'] == 2 and unavailable['available'] == 0
    assert unavailable['mean'] is unavailable['median'] is None
    assert display(None) == 'unavailable' and display(.5) == '0.50000'
    receipt = dict(cpu_job=os.environ['SLURM_JOB_ID'], status='completed_synthetic_scalar_audit_tests',
                   valid_anisotropic_and_zero_cases_passed=True, rejected=rejected,
                   generator_and_unavailable_summary_passed=True,
                   source_sha256=sha(Path(__file__)), actual_model_measurements=0, new_rollouts=0)
    write(OUT/'review_self_test.json', receipt)
    print('GRADIENT_REVIEW_SCALAR_TESTS_PASSED', flush=True)


def summarize(values):
    values = list(values)
    available = [x for x in values if x is not None]
    assert all(math.isfinite(x) for x in available)
    return dict(total=len(values), available=len(available),
                mean=mean(available) if available else None, median=median(available) if available else None,
                minimum=min(available) if available else None, maximum=max(available) if available else None,
                negative=sum(x < -1e-8 for x in available))


def display(value):
    return f'{value:.5f}' if value is not None else 'unavailable'


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    test = read(OUT/'review_self_test.json'); done(test['cpu_job'])
    assert test['source_sha256'] == sha(Path(__file__))
    plan = read(OUT/'plan.json')
    assert plan['identity_sha256'] == digest({k:v for k,v in plan.items() if k != 'identity_sha256'})
    done(plan['cpu_job'])
    for name, value in plan['sources'].items():
        assert sha(ROOT/name) == value, name
    pointer = read(OUT/'completed.json'); done(pointer['job'])
    assert sha(pointer['path']) == pointer['sha256']
    result = read(pointer['path']); directory = Path(pointer['path']).parent
    assert result['job'] == pointer['job'] and result['plan'] == plan['identity_sha256']
    assert result['actual_measurements'] == len(result['rows']) == 90
    assert result['policy_optimizer_updates'] == result['closed_loop_rollouts'] == 0
    assert sha(directory/'source_at_execution.py') == plan['sources'][str((BASE/'gradient_diagnosis.py').relative_to(ROOT))]
    summaries, table = {}, []
    expected = {(point['label'], row['reference']['key']) for point in plan['points'] for row in plan['rows']}
    assert len(expected) == 90
    assert {(r['point'], r['key']) for r in result['rows']} == expected
    for point in plan['points']:
        rows = [r for r in result['rows'] if r['point'] == point['label']]
        assert len(rows) == 30 and len({r['key'] for r in rows}) == 30
        proof = read(directory/(point['label']+'_state_unchanged.json'))
        assert proof['full_parameters_optimizer_rng_exact'] and proof['RNG_restored_after_diagnostic']
        assert proof['fingerprint'] == point['fingerprint'] and proof['policy_optimizer_updates'] == 0
        for row, selected in zip(rows, plan['rows'], strict=True):
            assert row['key'] == selected['reference']['key'] and row['index'] == selected['index']
            assert row['episode'] == selected['window']['episode_index'] and row['task'] == selected['window']['task_index']
            assert row['checkpoint_step'] == point['step'] and row['policy_optimizer_updates'] == 0
            assert set(row['metrics']) == set(GROUPS)
            for metric in row['metrics'].values():
                verify_geometry(metric)
            for key in RAW:
                assert math.isclose(row['metrics']['all_trainables'][key],
                                    sum(row['metrics'][g][key] for g in GROUPS[:-1]), rel_tol=1e-8, abs_tol=1e-10)
            for group in GROUPS:
                table.append(dict(point=point['label'], key=row['key'], task=row['task'],
                                  episode=row['episode'], group=group, **row['metrics'][group]))
        summaries[point['label']] = {g: {metric: summarize(r['metrics'][g][metric] for r in rows)
            for metric in ('euclidean_cosine', 'euclidean_auxiliary_to_main_norm',
                           'diagonal_moment_metric_cosine', 'diagonal_moment_metric_auxiliary_to_main_norm')}
            for g in GROUPS}
    out = OUT/('CPU_'+os.environ['SLURM_JOB_ID']); out.mkdir()
    with (out/'all_measurements.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
    for path in (Path(__file__), OUT/'plan.json', Path(pointer['path'])):
        (out/path.name).write_bytes(path.read_bytes())
    receipt = dict(cpu_job=os.environ['SLURM_JOB_ID'], utc=datetime.now(timezone.utc).isoformat(),
                   status='completed_all90_readonly_measurements_review', actual_measurements=90,
                   summaries=summaries, source_GPU=pointer, policy_optimizer_updates=0, new_rollouts=0,
                   source_sha256=sha(Path(__file__)),
                   interpretation='Local gradient relationships on30correlated clean training windows. Diagonal-moment metric is not an actual AdamW update, control effect or OOD outcome.')
    write(out/'summary.json', receipt)
    lines = ['# 已完成的clean只读梯度诊断', '',
             '三个已有权重点，同30个固定clean训练窗口、十任务各三个名义时间段。全部90测量保留，策略参数/optimizer/RNG不变凭据通过检查；没有策略更新、新checkpoint或Plus rollout。', '',
             '| 权重点 | 全参数梯度cosine中位数 | 负向窗口数 | 加权辅助/主梯度范数中位比 | 二阶矩度量cosine中位数 |',
             '|---|---:|---:|---:|---:|']
    for point in plan['points']:
        s = summaries[point['label']]['all_trainables']
        lines.append(f"| {point['label']} | {display(s['euclidean_cosine']['median'])} | "
                     f"{s['euclidean_cosine']['negative']}/{s['euclidean_cosine']['available']} | "
                     f"{display(s['euclidean_auxiliary_to_main_norm']['median'])} | "
                     f"{display(s['diagonal_moment_metric_cosine']['median'])} |")
    lines += ['', '辅助梯度已乘原权重0.001；主梯度包括原actionFM和有效时的videoFM。二阶矩对角度量没有模拟momentum、clipping、下一次二阶矩更新或weight decay，不能据其正负推断真实AdamW更新或闭环因果。', '',
              '30窗口不是90个独立示范；四个参数组（含零辅助梯度）均保留。不存在的cosine为unavailable，不补零。CPU检查核对实际GPU文件、完整case矩阵和计算一致性，不替代GPU中的真实forward/backward及状态比较。', '',
              '本诊断不证明OOD收益，也不自动启动新训练。下一项方法决策仍需结合固定140开发结果；不得用有利行或梯度方向代替真实任务成功率。', '',
              '[全部450行参数组测量](all_measurements.csv) · [完整汇总与来源](summary.json)。', '']
    (out/'findings.md').write_text('\n'.join(lines))
    write(OUT/'review_completed.json', dict(cpu_job=os.environ['SLURM_JOB_ID'], path=str(out/'findings.md'),
          summary=str(out/'summary.json'), summary_sha256=sha(out/'summary.json')))
    print('ALL90_READONLY_GRADIENT_MEASUREMENTS_REVIEWED', flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(); cli.add_argument('stage', choices=('test','review'))
    {'test':self_test, 'review':main}[cli.parse_args().stage]()
