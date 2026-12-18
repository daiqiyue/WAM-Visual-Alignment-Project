# 原生 action-key 对齐：学习进度入口

更新：2026-11-20 UTC。三组仍按各20000固定预算训练，新的完整共同验证点为10000。尚无本轮三组clean/OOD控制成绩，辅助拟合不能替代控制效果。

**[动态全部实测验证表：同20与完整142分开](training_review/validation_latest.md)**

## 共同10000更新：完整142窗口/71验证episodes

| 条件 | 动作FM | 相对自身C0 | 自身辅助KL相对C0 |
|---|---:|---:|---:|
| none | 0.004303638 | -0.813% | not used |
| current | 0.004345841 | +0.159% | -9.322% |
| future | 0.004341395 | +0.057% | -6.837% |

两个对齐组的动作FM均未优于匹配无对齐baseline；甚至略高于自身C0。自身辅助目标仍改善，但current/future的目标不同，不能用原始KL横向排名。不能据此宣布控制变好或变坏；仍需固定选点及真实闭环。保留20k预算、原teacher/head/LR/lambda及数据，不按波动改方案。

[完整142全部点](training_review/validation_full142_latest.csv) · [同20全部点](training_review/validation_matched20_latest.csv) · [所有8reader/两相机](training_review/validation_readers_latest.csv) · [本次不可变来源](training_review/validation_snapshot_d77fd77d49f56a38.json)。早期5000报告和已有图保留在[历史记录](training_review/learning_progress_before_common_full10000.md)，不把历史图称为最新10k图。

独立v111新head20k/GPU/CPU及完整恢复已完成，验证10k后回升，暂不加步数。[新head完整曲线](../v111_scratch_multilayer_head/learning_progress.md)。新head是冻结视频读出baseline，不是这三种action-key方法，也不是已完成AGRA/S-VAM集成。其20clean还没有策略结果；硬件预检查失败和排队不能当作policy失败或成功。

原三组仍按5k/10k/15k/20k里程碑中最低full142clean动作FM选点，不用rollout成绩选checkpoint。308train/71val后训练隔离，releasedC0见过libero_all。旧失败32不续训，旧v3正式3278与模型/协议/哈希保留。整体OOD接近clean目标未达到。
