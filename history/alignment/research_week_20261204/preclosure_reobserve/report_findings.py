"""Write a development report after the outcome and physical audits are complete."""

from .development import FIT, HERE, LOCK, read, sha


def main():
    verified_path = HERE / 'development_verified.json'
    verified = read(verified_path)
    statistics = read(HERE / 'development_readback.json')
    physics = read(HERE / 'physical_readback.json')
    assert verified['lock'] == statistics['lock'] == physics['lock'] == sha(LOCK)
    assert statistics['source'] == physics['summary'] == sha(verified_path)
    assert verified['direct'] == 442 and len(verified['rows']) == 320
    assert verified['plus_training_inputs'] == statistics['plus_training_inputs'] == 0
    assert physics['plus_training_inputs'] == physics['new_policy_rollouts'] == 0
    cutoffs = read(FIT)['fit']['thresholds']

    names = {'Clean': '原始场景', 'Background Textures': '背景纹理', 'Camera Viewpoints': '相机视角',
             'Language Instructions': '语言指令', 'Light Conditions': '光照',
             'Objects Layout': '物体布局', 'Robot Initial States': '机器人初态', 'Sensor Noise': '传感器噪声',
             'OOD': 'OOD 合计'}
    measures = statistics['comparisons']
    aligned = measures['current_aligned_head_vs_original']
    original = measures['current_old_head_vs_original']
    paired = measures['current_aligned_head_vs_current_old_head']
    rows = ['# 闭爪前重新定位的旧开发集结果', '',
            '比较覆盖固定 320 个 LIBERO-Plus Long 开局。两种视觉头各提交 221 条真实闭环。'
            '每组另有 99 个原生起步案例，复用了原动作和结果的验签记录。'
            '两组保留同一动作策略，使用 clean 示范选择检查时机并拟合视觉读出和门槛。',
            f'原视觉头和对齐头的接管门槛分别为 {100*cutoffs["current_old_head"]:.2f} cm 和 '
            f'{100*cutoffs["current_aligned_head"]:.2f} cm。比较衡量整个接管规则，包含各自校准的门槛。', '',
            '| 场景 | 原场景路由及回退 | 当前帧原视觉头 | 当前帧对齐视觉头 | 对齐头相对原视觉头的转胜／转败 |',
            '| --- | ---: | ---: | ---: | ---: |']
    order = ['Clean', *sorted(set(aligned) - {'Clean', 'OOD'}), 'OOD']
    for category in order:
        base, old, new = aligned[category], original[category], paired[category]
        totals = [base['reference_successes'], old['measured_successes'], base['measured_successes']]
        assert len({base['n'], old['n'], new['n']}) == 1
        assert new['reference_successes'] == totals[1] and new['measured_successes'] == totals[2]
        cells = ' | '.join(f'{count}/{base["n"]}' for count in totals)
        rows.append(f'| {names.get(category, category)} | {cells} | {new["gains"]} / {new["losses"]} |')

    rows.extend(['', '区间按十个任务重采样，仅描述这个已暴露开发面板。'])
    for comparison, label in ((aligned, '对齐头相对既有策略'),
                              (original, '原视觉头相对既有策略'),
                              (paired, '对齐头相对原视觉头')):
        data = comparison['OOD']
        low, high = data['descriptive_task_resample_95pp']
        rows.append(f'- {label}转胜 {data["gains"]}，转败 {data["losses"]}，净差 {data["delta_pp"]:+.2f}'
                    f' 个百分点，描述性 95% 区间 {low:+.2f} 至 {high:+.2f}。')

    arms = {'current_old_head': '原视觉头', 'current_aligned_head': '对齐视觉头'}
    rows.extend(['', '| 方法 | Clean 实际接管 | OOD 实际接管 | OOD 计划时点的视觉检查 |',
                 '| --- | ---: | ---: | ---: |'])
    for arm, label in arms.items():
        clean = statistics['intervention']['Clean'][arm]['switched']
        ood = sum(data[arm]['switched'] for category, data in statistics['intervention'].items()
                  if category != 'Clean')
        checked_ood = (r['arms'][arm]['source'] for r in verified['rows'] if r['category'] != 'Clean')
        checks = sum(len(record['checks']) for record in checked_ood if record is not None)
        rows.append(f'| {label} | {clean}/40 | {ood}/280 | {checks} |')
    rows.extend(['', '视觉检查数只包含计划时点的额外当前帧读取。两组仍需首帧参考，'
                 '此处未计时，也未将检查数换算成推理延迟。'])
    rescues = [row for row in statistics['prior_timing_development_only'] if row['oracle_gain']]
    rows.extend(['', '## 已有提前介入诊断的复查', '',
                 f'此前固定时点干预在已暴露诊断里救回 {len(rescues)} 案。'
                 '以下列出本轮在相同时点实际测到的偏移和各自的固定门槛。', '',
                 '| 案例 | 检查命令 | 原视觉头偏移 / 门槛 | 对齐视觉头偏移 / 门槛 |',
                 '| --- | ---: | ---: | ---: |'])
    for example in rescues:
        measurements = []
        for arm in arms:
            matched = example['arms'][arm]['matching_checkpoint']
            measurements.append('—' if not matched else
                                f'{100*matched[0]["offset_m"]:.2f} / {100*matched[0]["limit_m"]:.2f} cm')
        rows.append(f'| {example["case"]} | {example["tick"]} | {measurements[0]} | {measurements[1]} |')
    switches = {(e['case'], k) for e in verified['rows'] for k, arm in e['arms'].items()
                if arm['source'] is not None and arm['source']['switch'] is not None}
    assert len(physics['rows']) == len(switches)
    assert {(item['case'], item['arm']) for item in physics['rows']} == switches
    rows.extend(['', '## 接管的动作和物理变化', '',
                 '下表包含所有实际接管。动作差异使用从零开始的命令索引，双指接触使用执行步编号。',
                 '', '| 案例 | 方法 | 接管 / 首个动作差异 | 成功 旧 → 新 | 目标双指接触 旧 → 新 |',
                 '| --- | --- | ---: | ---: | ---: |'])
    for item in sorted(physics['rows'], key=lambda r: (r['case'], r['arm'])):
        stage = []
        for trajectory in (item['original'], item['takeover']):
            subject = trajectory['subjects'].get(item['target'], {})
            step = subject.get('sustained_bilateral_closed_step')
            stage.append('—' if step is None else str(step))
        first = item['first_action_change']
        rows.append(f'| {item["case"]} | {arms[item["arm"]]} | {item["switch"]} / '
                    f'{first if first is not None else "—"} | {item["original"]["outcome"]} → '
                    f'{item["takeover"]["outcome"]} | {stage[0]} → {stage[1]} |')
    rows.extend(['', '同一起点经过接管后状态可自然分歧。只重放已保存的动作和初始状态，两组成功数来自实际闭环。',
                 '此前锁定的独立确认仍为 19/20 clean、113/139 OOD，对应原生 87/139 OOD。'
                 '本轮使用已暴露开发集，无新增独立确认结果。', '',
                 '[逐案轨迹和配置](development_verified.json) · [配对统计](development_readback.json) · '
                 '[全部接管物理回执](physical_readback.json) · [固定协议](protocol.md)', ''])
    path = HERE / 'findings.md'
    with path.open('x') as f:
        f.write('\n'.join(rows))


if __name__ == '__main__':
    main()
