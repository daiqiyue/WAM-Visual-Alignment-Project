"""Read independently audited terminal validations for the fixed task-centroid comparison."""
import csv
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1] / "teacher_mean_alignment"
ARMS = ("mean_none", "mean_task")


def checked_json(receipt):
    data = Path(receipt["path"]).read_bytes()
    assert sha256(data).hexdigest() == receipt["sha256"]
    return json.loads(data)


def main():
    receipts = {}
    summary = []
    windows = {}
    identity = None
    for arm in ARMS:
        receipt = json.loads((STUDY / f"{arm}_TRAINING_VERIFIED.json").read_bytes())
        audit = checked_json(receipt)
        assert audit["arm"] == arm and audit["full20000_schedule_exact"]
        assert audit["final_full_AdamW_RNG_digest_verified"] and audit["result"]["step"] == 30000
        assert audit["validation_episodes_used_for_training"] == 0
        receipts[arm] = receipt
        for point in audit["validation"]:
            validation = checked_json(point)
            step = int(Path(point["path"]).stem.split("_")[-1])
            rows = validation["windows"]
            ids = [(r["key"], r["index"], r["episode"]) for r in rows]
            assert len(set(ids)) == len(ids) == 142 and validation["episodes"] == 71
            assert set(Counter(i[2] for i in ids).values()) == {2}
            if identity is None:
                identity = ids
            assert ids == identity and mean(r["mae"] for r in rows) == validation["action_mae"]
            summary.append(dict(arm=arm, updates=step-10000, action_MAE=validation["action_mae"],
                                action_FM=validation["action_fm"], task_external=validation["task_mean_MSE"][0],
                                task_wrist=validation["task_mean_MSE"][1], teacher_external=validation["teacher_mean_MSE"][0],
                                teacher_wrist=validation["teacher_mean_MSE"][1]))
            if step == 30000:
                windows[arm] = rows
    assert len(summary) == 16 and len(windows) == 2
    paired = defaultdict(list)
    for a, b in zip(windows["mean_none"], windows["mean_task"]):
        paired[a["episode"]].append(b["mae"] - a["mae"])
    out = HERE / "task_centroid_endpoint_20000"
    out.mkdir()
    with (out / "validation.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (out / "source_audits.json").write_text(json.dumps(receipts, indent=2))
    lines = ["# 新增 20,000 步的任务均值对照", "",
             "同一组 71 条独立 clean 示范，每条两个验证窗口。双方均已通过终点全状态和训练样本顺序审核。", "",
             "| 模型 | 动作 MAE | 动作流匹配损失 | 任务均值 MSE（外部 / 腕部） | 图像教师 MSE（外部 / 腕部） |",
             "|---|---:|---:|---:|---:|"]
    labels = {"mean_none": "无新增均值对齐", "mean_task": "任务均值对照"}
    for row in summary:
        if row["updates"] == 20000:
            lines.append(f"| {labels[row['arm']]} | {row['action_MAE']:.8f} | {row['action_FM']:.8f} | "
                         f"{row['task_external']:.6f} / {row['task_wrist']:.6f} | "
                         f"{row['teacher_external']:.6f} / {row['teacher_wrist']:.6f} |")
    improved = sum(mean(d) < 0 for d in paired.values())
    lines += ["", f"与无新增均值对齐组相比，任务均值组在 {improved}/71 条示范上的平均动作 MAE 更低。"
              "这些数值衡量 clean 示范上的拟合。控制收益由锁定开发案例的闭环成功率单独衡量。", "",
              "[全部验证点](validation.csv) · [独立训练审核和校验值](source_audits.json)"]
    (out / "findings.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
