# v18：2,000步追加读数

本页读取两新分支预定2,000步验证，不执行模型或改变策略。两组clean/optical语义平均loss均约0.502；相对1000步仍有实测改善，不能声称平台化。

| 模型 | Clean语义 | Optical语义 | Background语义 | 1000→2000语义变化 |
|---|---:|---:|---:|---:|
| native_theia_current | 0.498069 | 0.506425 | 0.628578 | -16.24% |
| native_memory_theia_current | 0.497324 | 0.505783 | 0.625204 | -16.22% |

同一验证集的train-only参照：global常量0.615394、camera常量0.580634、spatial模板0.420401、task-aware spatial模板0.283369。现在clean/optical学生已超过前两种参照，仍未超过保留位置的模板；背景学生约0.625–0.629，连global常量也尚未超过。这里只讨论辅助目标预测，不据此断言表示完全无用或能改善控制。

| 新方法 vs匹配控制 | Clean action FM变化 | Optical变化 | Background变化 |
|---|---:|---:|---:|
| native_theia_current vs native_official_aug | +5.59% | +0.59% | -10.98% |
| native_memory_theia_current vs native_official_memory | +6.25% | +1.79% | -5.20% |

同进度clean有退步，部分扰动loss改善，都保留。固定5000终点、两条训练继续，不根据这些数值调参。成功率仍须等实际闭环执行；140预留不运行。
