# 真实部署通过与有限首批rollout

更新UTC：2026-11-18T15:19:22.755114+00:00。上一goal轮有实际进展；本轮完成三个实际GPU部署准入核验，并新增独立已完成rollout核验及9000日志读出汇总。目标尚未达到。

三个固定7500checkpoint已在真实H100上完成严格恢复/部署测试，Slurm全部COMPLETED0:0，分配362/351/362秒，总1075GPU秒。336个FP32训练张量逐项恢复，教师与loss读出已删除；实际物理动作重复、IPC逐元素一致、8reader×4采样步、counter/cache/RNG重置均通过。此项不是任务成功率。

三个clean作业7158909/7158910/7158911实际RUNNING。独立progress_audit只读取并核对已完成metadata、规范物理起点、checkpoint与协议绑定、全部chunk随机数/计数器和录像，不执行策略、不重跑失败，不据部分结果筛选。

截至快照2026-11-18T15:16:46.666095+00:00，已核验3/420条，三模型共同完成1个案例；逐臂完成数{'none': 1, 'current': 1, 'future': 1}。这些是部分开发记录，不报告为完整clean/OOD成功率。

按事先清单首例clean_t00_i07，三组均成功（none252步、current252步、future251步）。选择该例不依赖结果。一个案例不证明控制收益或整体clean恢复；其余正负结果继续保留。

## 已有验证测量补充

读取已保存9000更新点的142窗/71episode验证记录，保留5184个逐reader/时间/相机/指标原始点，0新前向/0更新。近未来MSE相对共同起点仅变化约千分之一以内；future分支external0.336365、wrist0.410420。重复当前教师的离线MSE分别0.301649、0.438177：两个视角并非同向，不能笼统说未来预测全部优于或全部差于重复当前。

三个分支的预测变化MSE均差于各自零变化参照，尚无强烈的未来变化学习证据。固定读出表现弱不等于representation完全没有未来信息；也不能据此直接判定OOD成功率。辅助loss是SmoothL1+cosine而非这些MSE。

原始读出汇总：/path/to/shared/assets/cosmos_visual_alignment/v73_native_evaluation/progress/20261118T150030864103Z/readout_analysis/summary.json
汇总SHA256：ac8b819d3f555e76ed30b6f6d26df32beac9614c61023bb9c7d4e8c3a4654d05

训练限制不变：不提交新训练，旧10000段只完成当前段后做CPU审计；固定7500评测不替换权重。原v73未运行20k协议不改写。所有结果属于暴露的Long/LIBERO10开发子集，一个seed，不是完整Plus/未见final。
