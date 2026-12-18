# 独立预测通道：三组16次更新资格已完成

UTC 2026-11-19T00:19:12.217254+00:00。原无对齐7163410/当前7163411与恢复未来7163578均COMPLETED0:0；独立CPU7163598完成。三个模型各16次保留更新+2次恢复重放，共48保留更新、54次真实optimizer.step。不是5000步训练或闭环评测。

| 分支 | clean验证FM初始 | 16更新后 | 自身aux初始→末端 | 真正训练后action→state梯度L2 |
|---|---:|---:|---:|---:|
| 无对齐 | 0.00189449 | 0.00185972 | 0→0 | 4.78350e-7 |
| 当前教师对齐 | 0.00189449 | 0.00184962 | 2.965469→2.963233 | 1.21333e-6 |
| 未来教师对齐 | 0.00189449 | 0.00183984 | 2.663505→2.644757 | 1.10565e-6 |

20个验证窗口来自10个独立validation episodes，只能判断这个小检查没有明显动作目标退化。三臂aux标签不同，不能按其loss大小排名。16步不能证明充分学习、泛化、收敛、控制或OOD收益。全部实际episode级/每步原始值保留于Shared作业目录。

三个模型共同初始trainable SHA **27ad99c97b6cf2f0a6cbefe921cd49fda0c43f80fec9a8d089b7fca5ce46e19e** 完全相同。头仍为发布C0 pretrained base冻结+原Q/V LoRA，不是完整/从头重训动作头。原生784输入保留，新预测器与5.27M独立action读取通道可训，真实未来V-JEPA2仅用于loss。

## 正确性范围

- 真实完整Runtime对train0/validation0两个clean输入的物理8×7动作，在0更新时与未修改原策略完全一致，实际9query（1proprio+8action）与784memory保留。
- 三臂各509个应训练张量保存/恢复；无对齐473个、两对齐各509个非零AdamW参数状态。加载16checkpoint后第17次更新的全部参数、optimizer、RNG及action/aux/video/grad_norm精确重放，之后恢复到16。
- 去掉教师和loss-only heads，物理动作输出不变。两次reset后的第1/2动作chunk分别精确重放，counter、reference cache及临时reader/base上下文清空。
- 上表梯度来自真实16更新后的策略，不只是人工非零fixture；它证明动作目标可到达状态，但不是有益控制的证明。
- 仅同Runtime恢复，不把它说成已完成独立冷重建。新的全数据主训练会先独立重现前16步，并在新Runtime加载该真实checkpoint检验冷恢复。

资格使用训练前16窗口。coverage报告17个不同episodes/windows，是因为第17个窗口做了两次恢复验证；不能把验证重放算额外保留训练或更多独立示范。四个FM噪声重复也不是四个示范。308train/71validation可用划分仍保持。

## 基础设施失败与成本

未来原GPU7163412在C0搬到GPU时CUDA-capable devices busy/unavailable，0更新；536GPU秒完整保留。未确定硬件/驱动/绑定的根因，不说未来方法训练失败。只有该项独立恢复；另外两项原有效结果复用。

恢复先在分配GPU上验证算术、visible count1/current ordinal0，然后原科学脚本、模型、数据、seed、lambda、optimizer全部不变。新GPU7163578在另一节点完成557秒，三臂共同初始化与恢复证据均通过独立CPU。旧失败目录、日志、源码、GPU费用未覆盖。

本资格总分配 2621 GPU秒=0.72806小时，含536秒失败、staging/容量扫描/加载/验证。不是纯训练时间。中位更新实测无对齐0.979秒、当前1.617秒、未来1.240秒；只用于下轮运行时间估计，数据阶段/IO可能变化。没有GPU小时预算限制。

## 下一阶段与存储

实际三个16checkpoint大小353,514,013B、406,104,125B、406,104,125B，共1,165,722,263B。全部在课程Shared，均保留完整FP32参数/AdamW/RNG，没有改精度或冻结额外主干。

独立CPU7163701完成对两个实际非零checkpoint的RAM-only gzip测量：压缩后约92.9%/92.8%，仅节省约7%；原文件SHA字节恢复、所有参数/optimizer/RNG/metadata一致，没有写持久副本或改旧文件。不能假定5000时压缩率相同。[存储检查](../v92_checkpoint_io/README.md)。

Shared当前实际395,574,480,384B/400GB。5000计划将保存1000分析权重（无AdamW，不能当精确续训点）和5000完整恢复点；按保守未压缩大小预留新训练1.8GB、未来评测录像/metadata2.1GB及日志50MB，共3.95GB，先经过实际容量扫描。旧文件不删除，也不再使用20GB软预留限制。

CPU7163930正在执行独立数据/容量准入；全部308clean训练episodes、71独立验证episodes；新三臂分别从C0开始固定5000，原资格16只作重现参考，旧失败32模型不续步。评测固定5000和旧已暴露20clean+120Plus视觉开发案例/模型，清单在新成绩前锁定，不称完整Plus或未见final。本报告不把计划当完成；完整实际状态见v93。

C0发布前见过libero_all。新训练只cleanLIBERO10，无Plus图像、针对评测的增强、创新量加权W或在线教师输入。

[独立CPU证明](/path/to/Conv_AI/alignment/v91_parallel_predictive_qualification/completed.json) · [新主训练计划状态](/path/to/Conv_AI/alignment/v93_parallel_predictive_main) · [原GPU错误及恢复](/path/to/Conv_AI/alignment/v91_parallel_predictive_qualification/future_GPU_recovery/plan.json)。
