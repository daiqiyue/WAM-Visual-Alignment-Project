# v18：2,000步学习进展

两条训练仍未完成；这是固定中间点，不是新成功率。CPU6904644实际完成30秒，保留四设置各2000更新、合计8000原始行；每组已覆盖308训练episode和1987个不同窗口。验证为同20窗口／10独立validation episode，实际点0/500/1000/2000。

| 新分支 | 语义1−cos | vs匹配基线Clean FM变化 | Optical FM变化 | Background FM变化 |
|---|---:|---:|---:|---:|
| native_theia_current | 0.502247 | +5.59% | +0.59% | -10.98% |
| native_memory_theia_current | 0.501554 | +6.25% | +1.79% | -5.20% |

语义验证从1000到2000步约下降16.2%，尚不支持平台期判断；clean动作loss相对控制更高，背景loss更低，均如实保留。不得把这些loss当闭环成功率。

CPU6904400的train-only参照为global常量0.6154、per-camera常量0.5806、spatial模板0.4204、task-aware spatial模板0.2834。当前clean/optical语义读出已超过前两者，未超过空间模板。background语义约0.625–0.629仍高于global常量；不能只看平均loss下降便声称背景语义鲁棒。

这些参照的能力不同：空间模板利用patch位置，task模板还知道任务ID，不能把它们都称完全无条件预测；未超过强模板也不证明动态表征毫无作用。固定5000终点和原训练配方继续，不用中期成绩挑checkpoint或改权重。

所有图由AI实际查看，human review为0。旧原始图、1k报告与失败记录均保留。

![Validation losses](/path/to/shared/assets/cosmos_visual_alignment/figures/v18_current_theia/actual_02000/validation_losses.png)

![Training losses](/path/to/shared/assets/cosmos_visual_alignment/figures/v18_current_theia/actual_02000/training_losses.png)
