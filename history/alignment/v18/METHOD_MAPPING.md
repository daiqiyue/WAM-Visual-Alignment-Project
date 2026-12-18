# v18 方法和可比范围

| 设置 | Memory loss | Current Theia loss | 来源 |
|---|---:|---:|---|
| Augmentation only | 0 | 0 | v16 seed0固定5000、40开发case已完成，原样复用 |
| + Memory | 0.1 | 0 | v16 seed0固定5000、40开发case已完成，原样复用 |
| + Theia | 0 | 1.741900182239548 | v18独立C0，5000训练与40开发case已完成 |
| + Memory + Theia | 0.1 | 1.741900182239548 | v18独立C0，5000训练与40开发case已完成 |

Theia为冻结的已下载base patch16/224，固定clean当前external/wrist图像的patch特征作loss目标，不在线运行。H17当前392位置→FP32 LN2048/Linear768→392×768，与target作1−cosine；clean/aug各半，保留原clean video FM与clean/aug action FM。teacher绝不作为actor输入，未来位置仍来自噪声。新目标已验证实际video LoRA梯度非零。

Memory为8个actor实际读取memory的aug→stopgrad(clean)相对MSE。该clean目标随学生变化，与固定外部Theia目标不同。8个memory仍为H17＋各depth小残差；不能称与原AGRA多层representation完全等价。

除4个仅用于loss的head参数张量外，原动作与视频结构、数据、LR、训练预算相同。零教师权重16步已证明旧336参数／optimizer／native动作完全一致，因此有依据复用旧seed0控制；这个证明不把新语义训练带来的全局clip变化排除为系统差异。

两个新semantic16 checkpoint已真实恢复并移除head，原生动作严格等值，无在线教师。最终5000 checkpoint已实际逐一恢复、移除loss-only head并通过8组原生评测及CPU终审。

这是当前语义监督的新改编，不是原论文完整AGRA、S-VAM或Robust-WAM复现。一个新training seed、已暴露40开发case、已知光学增强家族；不支持未见家族或完整LIBERO-Plus结论。v3正式结果和v17三seed保留，不混为新方法三seed。

状态和作业入口见README.md、continuation_eval_locked_full_running.json。


当前评测调度更新：evaluation_sharded/456来源已锁定且CPU6905269实际通过，GPU6905029证明40案例重排后的起点观察／物理状态精确一致，无策略动作。两模型×4组×10例仍是同80新有效执行，只是更多GPU并行，不改变训练、loss、checkpoint、动作或RNG协议。旧80控制复用与旧336零教师精确等值证明保留；新成绩仍为空。入口continuation_parallel_eval_locked_full_running.json。


本轮完整控制结果：Theia clean10/10 OOD18/30；Memory＋Theia clean10/10 OOD20/30，对照Aug10/10/18/30、Memory9/10/21/30，80新＋80旧全部实际审计。没有Theia额外净OOD收益，未扩3seed。当前只读feature-drift GPU6906839/CPU6906840，固定20验证窗口／C0和5000，源自相同已完成v17度量；不训练或新增rollout，不将loss下降等同控制改善。入口completed_findings.md与continuation_cohort_completed_diagnostic_running.json。


当前诊断修订：索引错误和CPU环境入口错误均只影响新只读诊断，不属于已训练方法实现问题。revision2 CPU6907159→GPU6907160→CPU6907161尚未完成；使用原全局验证索引与900+i/1900000+i种子，并在已有模型环境实读20窗口后才启GPU。原正式结果不改。
