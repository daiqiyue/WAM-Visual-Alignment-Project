"""Document completed evidence only; do not modify frozen probes or policy results."""
from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone

ROOT = Path('/path/to/Conv_AI')
BASE = ROOT / 'alignment/v48'
EXEC = BASE / 'layout_v3'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def put(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')

def prepend(path, text):
    previous = path.read_text() if path.exists() else ''
    if text.splitlines()[0] not in previous:
        path.write_text(text + '\n\n---\n\n' + previous)

def main():
    utc = datetime.now(timezone.utc).isoformat()
    proof = json.loads((EXEC / 'completed.json').read_text())
    summary_path = Path(proof['summary'])
    assert proof['status'] == 'completed' and sha(summary_path) == proof['summary_sha256']
    result = json.loads(summary_path.read_text())
    assert result['paired_sources'] == 30 and result['view_time_rows'] == 120
    assert result['new_training_updates'] == result['new_policy_rollouts'] == 0
    rows = result['summaries']
    reviewed = []
    observations = {
        0: '腕部物体深度轮廓在背景变化后变淡；不能称为纹理不变。',
        1: '篮子轮廓保留，但配对深度对比和相对水平改变。',
        2: '腕部背景变化引入额外深度结构，粗物体轮廓仍在。',
        3: '外部整体深度对比明显变化；腕部物体形状较稳定。',
        4: '杯子形状保留，外部深度对比压缩，腕部相对层次变化。',
        5: '杯子及容器可辨认，背景变化仍改变腕部深度水平。',
        6: '外部轮廓基本保留；腕部小物体对比变化，平面并不完全稳定。',
        7: '篮子轮廓在，但腕部篮内物体的深度对比明显减弱。',
        8: '外部物体轮廓基本保留；腕部上下区域深度结构变化。',
        9: '外部夹持杯子与另一杯子的相对深度/对比发生变化；腕部前景轮廓仍在。',
    }
    for task in range(10):
        path = EXEC / 'results/panels' / f'task{task}_Background.png'
        reviewed.append(dict(task=task, path=str(path), sha256=sha(path),
            actually_AI_viewed=True, observation=observations[task]))
    put(EXEC / 'visual_review.json', dict(status='completed', utc=utc,
        reviewer='AI visual inspection in conversation; no human review claimed',
        scope='All ten fixed Background panels, clean/OOD, both views, offsets 0/+2; not full videos or depth ground truth',
        selection='All task0 through task9 Background panels, independent of favorable outcomes',
        panels=reviewed))
    lines = ['# 显式相对深度教师：完成的候选诊断', '',
        '仅复用旧开发同状态图像，未训练策略、未新增控制rollout，也没有深度真值。30对图像来自10个任务；70组去重双帧序列不是70个独立示范。', '',
        '| 类别 | 相机 | log-depth MSE | 配对空间相关 | OOD误差/正常短时变化 | 动态差值误差/正常短时变化 |',
        '|---|---|---:|---:|---:|---:|']
    for row in rows:
        lines.append('|'+row['category']+'|'+row['camera']+'|'+
            f"{row['normalized_log_depth_MSE']:.6f}|{row['within_depth_map_correlation']:.4f}|"+
            f"{row['OOD_error_over_clean_temporal_change']:.3f}|{row['delta_error_over_clean_temporal_change']:.3f}|")
    lines += ['',
        '每个数先在任务内平均再跨10任务平均。误差比值以该任务同视角clean的0→+2变化为分母；短间隔变化很小，不能把比值直接解释为控制风险倍数。MSE不与768维Theia表示横向排名。', '',
        '空间相关较高并不意味着几何数值稳定。全部10张背景配对图已实际AI查看：粗物体轮廓通常保留，深度对比、水平和部分腕部结构仍随纹理改变；没有人工审阅或米制准确性结论。背景腕部正确任务检索仅8/20，传感器外部仅6/20；这是配对检索，不能称为语义准确率。传感器腕部20/20及零误差来自RGB本来未变，不是鲁棒性证据。', '',
        '首序列同输入/RNG重复的池化结果最大差0，全部缓存有限且非恒定。共71次双帧教师前向、142帧次；重复帧次不扩充独立样本数。实际教师提取11.298秒，程序59.007秒，GPU作业288秒；峰值Torch分配5,946,099,712 bytes。', '',
        '成本保留失败：原CPU7096313失败44秒；独立别名检查7096452完成223秒；GPU7096511在模型前向之前因缺少batch维失败154秒；实际像素/顺序回归CPU7097007完成12秒；GPU7097041完成288秒。新GPU分配合计442秒（0.12278 GPU-hours），不是只报成功提取时间。原未分配GPU7096332取消、0秒。', '',
        '加载修复只涉及本候选：safetensors省略共享LayerNorm的六个别名，按真实Parameter对象身份重建后严格加载，拒绝真正缺失的独立参数；随后补回官方API的batch维，像素和顺序逐位一致。既有S-VAM/AGRA权重和正式结果未改写。', '',
        '使用固定DA3 anyview四层backbone与完整DualDPT，FP32权重/BF16 backbone/FP32 DPT，官方504处理，两相机独立、0/+2联合序列。log-depth减双帧共同中位数，池化14×14。未加载metric/pose/GS分支，不声称完整nested API等价。', '',
        '**决定：暂不准入深度策略训练。** 当前证据支持“有粗几何形状、但受背景及传感器影响”，不足以证明它提供更可靠的对齐目标。先完成已经锁定的匹配动作头训练和开发闭环；不根据本诊断同时更换教师、头、层、学习率和损失。旧开发诊断缓存严格隔离，不进入clean训练目标。', '',
        '[完整原始结果](layout_v3/results/summary.json) · [全部逐相机时间点](layout_v3/results/measurements.csv) · [实际图像审阅](layout_v3/visual_review.json) · [完成凭据](layout_v3/completed.json)', '']
    (BASE / 'findings.md').write_text('\n'.join(lines))
    decision = dict(status='completed_diagnostic_policy_training_not_admitted', utc=utc,
        summary_sha256=proof['summary_sha256'], GPU_seconds_including_failure=442,
        new_policy_rollouts=0, new_training_updates=0, policy_success=None,
        reason='Coarse shape preserved but calibrated mismatch remains large versus clean short-time change; weak wrist/background and external/sensor retrieval. No control benefit measured.',
        next_action='Finish already fixed matched 50k head experiments and 20k motion branch; no new depth training on present evidence.')
    put(BASE / 'decision.json', decision)
    plan_path = BASE / 'RUN_PLAN.yaml'
    run = json.loads(plan_path.read_text())
    run.update(status=decision['status'], authoritative_execution='layout_v3',
        GPU_probe='completed7097041', result='findings.md',
        training='notrun', policy_qualification='notadmitted',
        summary_sha256=proof['summary_sha256'])
    put(plan_path, run)
    put(EXEC / 'RUN_PLAN.yaml', dict(status='completed', plan_sha256=result['plan_sha256'],
        GPU_job=7097041, CPU_preflight=7097007, new_training_updates=0,
        new_policy_rollouts=0, policy_training='notadmitted', storage_cap_bytes=400000000000))
    (EXEC / 'METHOD_MAPPING.md').write_text('仅冻结DA3相对深度诊断；两相机独立，RGB0/+2共同序列。teacher.py + alias_loader_v2 + batch_adapter_v3；严格加载及像素顺序回归已通过。不含policy/action head/optimizer，不称作S-VAM或AGRA复现。OOD缓存仅诊断，未进入训练。\n')
    brief = '# 最新：显式深度诊断完成，未准入策略训练\n\n30对/10任务/120相机时间点全部完成；70组去重双帧、71次教师前向。重复首序列最大差0。粗形状常保留，但背景和传感器仍改变深度；高相关不等于数值稳定或控制收益。失败与修复记录保留，总GPU442秒。新训练0、新rollout0。[实际结果](findings.md)。'
    prepend(BASE / 'STATUS.md', brief)
    prepend(BASE / 'README.md', brief)
    prepend(EXEC / 'STATUS.md', brief.replace('(findings.md)', '(../findings.md)'))
    prepend(BASE / 'METHOD_MAPPING.md', '最新执行入口为layout_v3，已完成诊断；修复共享参数别名和API batch维，仅作用于新诊断，不修改旧policy。实测不支持自动准入策略训练，见findings.md。')
    print(json.dumps(dict(status='completed_evidence_documented', summary_sha256=proof['summary_sha256'], panels_actually_viewed=10, training_admitted=False)))

if __name__ == '__main__':
    main()
