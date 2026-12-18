# 两组模型的真实clean开发结果

两组均为seed0、固定2000步，从共同C0独立训练。这里仅汇总预先固定的十个clean案例（每任务init0），尚无完整OOD或三模型对照结果。

| 设置 | 成功数 | 成功率 | 真实520步失败 | 基础设施错误 |
|---|---:|---:|---:|---:|
| 背景增强基线 | 9/10 | 90.0% | 1 | 0 |
| 背景增强＋读取对齐 | 9/10 | 90.0% | 1 | 0 |

两组十个成功/失败标签完全相同；本子集没有对齐新增成功或新增失败。失败均保留，没有重跑以改善成绩。

全部20条记录、十组配对起点与输入，以及counter、缓存、随机种子和动作轨迹均通过程序核验。这不是人类录像审阅。

失败case：{'native_background_aug': ['clean_case009'], 'native_background_readout': ['clean_case009']}

OOD评测仍继续，光度增强基线仍训练；本轮最多120条新增rollout、40个共同起点案例保持锁定。不按这里的结果修改未完成训练或选择checkpoint。

逐案结果及录像路径：clean_completed_by_case.csv；原始核验：clean_completed_partial.json；配对关系：clean_completed_paired_cases.csv。
