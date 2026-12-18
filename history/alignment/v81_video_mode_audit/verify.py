"""CPU verification/presentation of the actual frozen-weight GPU diagnostic."""
import json
from pathlib import Path
import math
from v33.common import ROOT, write, now, sha, digest

BASE = ROOT / 'alignment/v81_video_mode_audit'


def main():
    p = json.loads((BASE / 'plan.json').read_text())
    assert p['identity_sha256'] == digest({k:v for k,v in p.items() if k != 'identity_sha256'})
    for filename, wanted in p['sources'].items():
        assert sha(ROOT / filename) == wanted, filename
    receipt = json.loads((BASE / 'GPU_completed.json').read_text())
    source = Path(receipt['results']) / 'completed.json'
    assert sha(source) == receipt['source_sha256']
    d = json.loads(source.read_text())
    assert d['status'] == 'completed' and d['plan_sha256'] == p['identity_sha256']
    assert d['new_updates'] == d['new_rollouts'] == d['backward_calls'] == 0
    assert d['optimizer_constructed'] is False
    expected = {(stage,index,family) for stage in ['C0','none20000']
                for index in p['validation_indices'] for family in p['seed_families']}
    assert {(r['stage'],r['index'],r['seed_family']) for r in d['rows']} == expected
    assert len(d['rows']) == len(expected)
    assert len(d['stages']) == 2
    for stage in d['stages']:
        assert stage['trainable_parameters_unchanged'] and stage['no_parameter_gradients_accumulated']
        assert stage['fingerprint_before'] == stage['fingerprint_after']
    for row in d['rows']:
        assert row['sample'] == p['validation_sample_keys'][str(row['index'])]
        assert row['initial_inputs_exact'] and row['GT_future_in_condition'] is False
        assert row['video_seed'] == p['seed_families'][row['seed_family']] + row['index']
        assert [f['training'] for f in row['forwards']] == [False,False,True]
        assert [f['grad_enabled'] for f in row['forwards']] == [False,False,True]
        assert row['forwards'][0]['inputs'] == row['forwards'][1]['inputs'] == row['forwards'][2]['inputs']
        for i, flags in enumerate(row['feature_requires_grad']):
            assert set(flags) == {'8','17','27'} and all(value is (i == 2) for value in flags.values())
        for name in ['eval_repeat','actual_train_vs_eval']:
            values = [row[name]['flow'], *row[name]['hidden'].values(),
                      *[v for route in row[name]['actions'].values() for v in route.values()]]
            for metric in values:
                assert metric['bitwise_exact'] == (metric['reference_sha256'] == metric['candidate_sha256'])
                assert all(math.isfinite(metric[k]) and metric[k] >= 0
                           for k in ['max_abs','mean_abs','relative_L2','reference_RMS'])
                if metric['exact']:
                    assert metric['max_abs'] == metric['mean_abs'] == metric['relative_L2'] == 0
    aggregates = []
    for stage in ['C0','none20000']:
        group = [r for r in d['rows'] if r['stage'] == stage]
        for comparison in ['eval_repeat','actual_train_vs_eval']:
            for label, getter in [('flow',lambda r:r[comparison]['flow']),
                                  *[(f'H{k}',lambda r,k=k:r[comparison]['hidden'][str(k)]) for k in [8,17,27]],
                                  *[(route+'_environment_action',lambda r,route=route:r[comparison]['actions'][route]['environment'])
                                    for route in ['learned32','native_dense784']]]:
                measured = [getter(r) for r in group]
                aggregates.append(dict(stage=stage,comparison=comparison,tensor=label,
                                       max_abs=max(v['max_abs'] for v in measured),
                                       all_numerically_exact=all(v['exact'] for v in measured),
                                       all_bitwise_exact=all(v['bitwise_exact'] for v in measured)))
    changed = any(not x['all_numerically_exact'] for x in aggregates if x['comparison'] == 'actual_train_vs_eval')
    result = dict(status='completed_CPU_verified', utc=now(), source=str(source), source_sha256=sha(source),
                  plan_sha256=p['identity_sha256'], aggregates=aggregates,
                  mode_difference_observed=changed, windows=d['windows'], episodes=d['episodes'],
                  paired_observations=len(expected), noise_families_not_independent_demonstrations=True,
                  new_updates=0,new_rollouts=0)
    lines = ['# 完整视频主干：真实训练/推理模式一致性检查', '',
             f'UTC {result["utc"]}。实际GPU {d["GPU_job"]} / {d["GPU_name"]}；0优化器更新、0 backward、0新增rollout。', '',
             f'复用固定旧验证集{d["windows"]}个窗口、{d["episodes"]}个episodes。C0与固定none20k各自比较；两组噪声种子复用原训练/验证规则，不作为独立示范计数。', '',
             '原始action_conditioning_pass负责真实视频前向：训练条件使用train_mode与enable_grad，验证条件使用eval与no_grad。hook核实三次前向的latent、mask、时间步、文本和padding输入完全相同。当前与未来噪声位置、原始精度及归一化均保留。', '',
             '| 权重 | 对比 | 张量 | 最大绝对差 | 数值完全一致 | 字节完全一致 |',
             '|---|---|---|---:|---|---|']
    for a in aggregates:
        lines.append(f'| {a["stage"]} | {a["comparison"]} | {a["tensor"]} | {a["max_abs"]:.8g} | {a["all_numerically_exact"]} | {a["all_bitwise_exact"]} |')
    lines += ['', '## 能支持的结论', '']
    if changed:
        lines += ['固定输入下观察到训练/推理模式差异，详见原始逐窗口及种子记录。需区分合法的训练算子行为、数值核选择和真实实现问题；不能直接认定这解释全部clean退化。原同权重784-token恢复20/20的证据仍保留，本检查不修改任何正式模型。']
    else:
        lines += ['本次固定窗口与噪声下，完整视频前向及相应动作读取未观察到训练/推理模式数值差异。因此这项补测没有提供新的模式不一致解释；原接口兼容性诊断仍是主要直接证据。']
    lines += ['', '## 边界', '',
              '只检查旧C0/none20k、两个任务的少量固定验证窗口，不宣称覆盖全部数据或排除所有错误。这里比较相同输入的计算一致性，不把实际训练/执行噪声分布差异等同为代码错误。未执行动作，不提供新的闭环成功率或OOD收益证据；不继续训练、不改变head/teacher/LR/精度。', '',
              f'原始GPU记录：{source}', '']
    write(source.parent / 'CPU_verified.json', result)
    (source.parent / 'findings.md').write_text('\n'.join(lines))
    write(BASE / 'completed.json', dict(status='completed', results=str(source.parent),
                                       report=str(source.parent / 'findings.md'),
                                       report_sha256=sha(source.parent / 'findings.md'),
                                       source_sha256=sha(source), plan_sha256=p['identity_sha256'],
                                       mode_difference_observed=changed,new_updates=0,new_rollouts=0))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
