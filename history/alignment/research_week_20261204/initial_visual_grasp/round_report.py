"""Write a joint report from completed direct rollouts and independent physics replay."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
def load_json(path):
    return json.loads(path.read_bytes())

def main():
    results = HERE/'results'
    direct = load_json(results/'verified.json')
    stages = load_json(results/'stage_review.json')
    physics, = HERE.glob('physics_*/verified.json')
    clean, = HERE.glob('CPU_*/verified.json')
    clean_counts = load_json(clean)['totals']
    measures = load_json(physics)['metrics']
    native = load_json(HERE.parents[1]/'native_kv_alignment_followup/development/summary.json')['metrics']
    assert native['OOD']['successes']=={'contact_native_15k':66,'joint_current_kv':65}
    assert len(direct['assets'])==240
    md=['# 原生动作接口与首帧抓取控制','',
        '## 原生 784-token 的 V-JEPA2 配对实验','',
        '保持原动作 DiT。两组从同一 v184 10k checkpoint 和 AdamW 状态出发，先完成 16 步真实保存与冷恢复，再对齐同序 5,000 次更新的终点。无新增对齐组复用已通过等价性核验的训练和评测。308 条训练示范全部来自原始 clean LIBERO-10。发行 C0 有 libero_all 预训练历史。','',
        '| 模型 | Clean | 光照 | 背景纹理 | 传感器 | OOD |','|---|---:|---:|---:|---:|---:|',
        '| v184 10k 起点 | 20/20 | 36/40 | 13/40 | 23/40 | 72/120 |',
        '| 15k 同步数对照 | 20/20 | 34/40 | 12/40 | 20/40 | 66/120 |',
        '| 15k V-JEPA2 K/V 对齐 | 20/20 | 35/40 | 11/40 | 19/40 | 65/120 |','',
        '对齐相对同预算对照增加 4 次、失去 5 次。任务重采样的净差区间为 −5.00 至 +4.17 个百分点。20 个固定验证窗的对齐 KL 从 2.393391 降至 2.390258，同预算对照为 2.392484。维持 784 原生输入可保住 clean 水平，这个对齐目标未显示额外 OOD 控制收益。','',
        '[训练与逐案证据](../../native_kv_alignment_followup/current_result.md)','',
        '## 首帧视觉能否改善完整任务','',
        f"固定同一套 clean 示范轨迹和动作控制器。独立的 70 个 clean 示范开局中，DINOv2 实际抓起首个目标 {clean_counts['dino']}/70，任务位置先验 {clean_counts['prior']}/70，错配标签 {clean_counts['dino_shuffled']}/70，原生视觉定位 {clean_counts['memory']}/70。验证开局到训练中最近同任务物体位置的中位距离 0.38 cm。",'',
        '完整任务中，先从一对相机图像估计位置，再检索和平移 clean 示范动作，抓取时段之后由 v184 执行其余任务。对照组使用相同控制器。测试中只用首帧图像、本体状态和任务指令。新增 120 条实际执行，原生 40 条重用；每组一条轨迹对应一个开局。','',
        '| 策略 | Clean | 光照 | 背景纹理 | 传感器 | OOD |','|---|---:|---:|---:|---:|---:|']
    for a,label in [('native','v184'),('prior','任务位置先验'),('dino_shuffled','错配 DINOv2'),('dino','DINOv2')]:
        cells=[direct['scores'][c] for c in ('Clean','Light Conditions','Background Textures','Sensor Noise','OOD')]
        md.append('| '+' | '.join([label]+[f"{s[a]}/{s['n']}" for s in cells])+' |')
    md.append('')
    for a,name in [('native','v184'),('prior','位置先验'),('dino_shuffled','错配监督')]:
        p=direct['pairs']['OOD'][a]
        md.append(f"DINOv2 相对{name}在 OOD 新增 {len(p['won'])} 个成功、失去 {len(p['lost'])} 个成功。")
    c=stages['counts']
    md.extend(['',f"独立物理重放中，DINOv2 的 OOD 定位误差为 {measures['dino']['OOD']['mean_cm']:.2f} cm，位置先验为 {measures['prior']['OOD']['mean_cm']:.2f} cm。DINOv2 在演示控制结束前抓起 {c['by_handoff']}/30，全程至少一次抓起 {c['ever']}/30，原生为 {c['native_ever']}/30。DINOv2 中有 {len(stages['failed_after_early_grasp'])} 个已在接管期抓起的案例最终未完成任务。",'',
               '首次传感器作业 7556784 在发出第一个动作前未通过首帧一致性检查，作为基础设施错误保留。恢复后继续逐项校验起始物理状态、相机、本体、指令与原生首个动作块。所有真实超时均计入分母。两项实验使用已暴露开发案例；正式留出未打开。本轮没有使 OOD 接近 clean 的独立证据。','',
               '冻结视觉模型的 clean 读出拟合分配了 425 H100 秒。四个有效闭环分片共 3,551 H100 秒，首次传感器零动作退出另用 83 秒。合计 1.1275 分配 H100 小时，CPU 复核另计。', '',
               '[直接任务逐案](results/cases.csv) · [首目标与后续任务逐案](results/paired_stages.csv) · [三组物理指标](results/stage_review.md) · [clean 首目标检查](CPU_7556638/findings.md) · [扩展判据](expansion.md)','',
               '预注册的扩展门槛'+('已通过，下一步是在其余锁定开发开局检验可重复性。' if stages['expansion_gate_passed'] else '未通过。保留当前 40 个完整开局的结果，结束该控制器的扩大评测。')])
    (HERE/'round_findings.md').write_text('\n'.join(md)+'\n')

if __name__=='__main__':
    main()
