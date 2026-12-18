"""Write the complete freeze-checked action-continuation evidence in Chinese."""
from argparse import ArgumentParser
import json
from pathlib import Path


def assemble(result, verified):
    assert result["cases"] == len(result["case_results"]) == 56 and not result["partial"]
    total = result["continuation"]
    primary = total["ood"]
    assert primary["n"] == 48 and total["clean"]["n"] == 8
    names = {
        "clean": "Clean", "ood": "OOD 合计", "Background Textures": "背景纹理",
        "Camera Viewpoints": "相机视角", "Light Conditions": "光照", "Objects Layout": "物体布局",
        "Robot Initial States": "机械臂初始状态", "Sensor Noise": "传感器噪声",
    }
    table = [
        "| 开局 | 原动作带 | 姿态门控 | 视觉门控 | 视觉新增 / 失去成功 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, title in names.items():
        item = total[key]
        successes = " | ".join(f'{item[a]}/{item["n"]}' for a in ("archive", "pose", "visual"))
        table.append(f'| {title} | {successes} | {item["paired_gain"]} / {item["paired_loss"]} |')
    raw = result["detector"]["ood"]["original"]
    p, v = (raw["arms"][a] for a in ("pose", "visual"))
    first = [
        "# 视觉脱手判断与冻结动作专家的闭环续接",
        "",
        "固定两个已暴露的杯碟任务，48 个 LIBERO-Plus OOD 开发案例和 8 个 clean 案例。"
        "每组沿用同一段已保存动作，只有门控触发后才由冻结 v184 动作专家根据新观测继续产生动作。"
        "同一初始物理状态、观测前缀、动作上限及绝对步数随机规则均已核对。起点配对，随后物理状态可分歧。",
        "",
        *table,
        "",
        f'两种门控的切换决定在 {total["clean"]["same_switch"] + primary["same_switch"]}/56 案例一致。'
        f'执行动作实际发生差异的案例为 {verified["action_changed_at_least_once"]}/56。'
        f'视觉减姿态的 OOD 整任务成绩差为 {primary["visual_minus_pose_pp"]:+.2f} 个百分点。'
        "相同时刻触发的两个条件复用同一条已核验的轨迹。"
        "实际成败只说明这个开发对照中的变化。",
        "",
        f'固定原动作带的 OOD 读出 Brier 为姿态 {p["case_weighted_brier"]:.3f}、'
        f'视觉 {v["case_weighted_brier"]:.3f}。二者在 {raw["cases_with_opportunity"]} 个有窗口的 OOD 案例中，'
        f'分别提出 {p["switches"]}、{v["switches"]} 次续接，其中 {p["unsupported_switches"]}、'
        f'{v["unsupported_switches"]} 次当时没有观察到稳定脱手放置。'
        "判别概率的改善与闭环收益分开报告。",
        "",
        "基础设施退出与策略终点分开记录。已有有效结果只计一次。独立汇总核实了实际动作数组、"
        "原动作前缀、同分配重渲染读出、切换观测与随机数规则。封存 306 例保持封存。",
        "",
        "[闭环逐案 CSV](report.csv) · [完整读出与分组统计](report.json) · [图表](learned_handoff.pdf) · [唯一分歧的物理记录](single_gate_disagreement.json)",
    ]
    return "\n".join(first) + "\n"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("readback", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    findings = assemble(json.loads(args.report.read_bytes()), json.loads(args.readback.read_bytes()))
    with args.out.open("x") as stream:
        stream.write(findings)
