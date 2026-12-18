# v16 完成结果：官方光学增强与实际动作 memory 对齐

两组独立从发布 C0 开始，seed 0、各 5,000 次更新，80 条旧开发 rollout 全部完成并通过审计。**OOD 出现有限正向信号，同时 clean 退化；目标尚未达到。**

| 设置 | Clean | OOD | Lighting | Background | Sensor |
|---|---:|---:|---:|---:|---:|
| 同增强、无对齐 | 10/10 (100%) | 18/30 (60%) | 8/10 | 6/10 | 4/10 |
| 同增强 + memory 对齐 0.1 | 9/10 (90%) | 21/30 (70%) | 9/10 | 6/10 | 6/10 |

唯一配对因素是辅助权重 0 / 0.1：将增强观察产生的八组实际动作 memory 对齐到同次更新中 stop-gradient 的 clean memory。保留原动作专家、rank8 action/video LoRA、八层 residual readers、LR、数据、增强和视频/动作目标。这是自一致性改编，不是外部教师蒸馏，也不称为原 S-VAM。

OOD 三增零损：plus_case018（任务6，light18）、020（任务6，Fog9/noise39）、026（任务8，Fog4/noise34）；收益集中在两个任务。clean_case009（任务9，微波炉）为唯一 clean 损失，方法实际520步失败，保留而不重跑。9个此前共同失败案例中，基线0/9、方法1/9，仅020成功；该事先固定子集不是完整benchmark。所有22个策略失败都通过真实520步终止检查，基础设施错误0。

按10任务重采样的描述性 OOD 差值区间为 [0,+23.33]pp，点估计 +10pp。它不包含训练 seed 的不确定性，不能证明普遍或稳定收益。clean–OOD 差距从40pp变20pp，只有其中10pp来自 OOD 提升，另10pp来自clean退化，不能全部解释为鲁棒性提高。

## 审计、覆盖与限制

40个案例的两模型物理起点/输入逐项精确配对；同任务 clean 与其 OOD 案例的60组物理起点也全部精确一致，初始proprio哈希全部一致。执行后状态自然分歧，不宣称轨迹始终同状态。counter/cache/RNG、所有动作、视频、checkpoint和源码绑定均通过，未放宽主审计门槛。

各模型实际5000次动作更新，4878次满足原有效未来门槛的视频FM更新；308训练episodes、1987个不同窗口，非5000条独立示范。20验证窗口来自10个独立验证episodes；原71验证episodes未转入训练。训练有2509次光度增强、2491次官方光学增强，50个family×severity组合全部出现。

这是已暴露的40案例开发子集、单训练seed、训练已见的官方光学家族/强度，不是完整LIBERO-Plus，不是未见扰动家族泛化。评测物理状态与训练/C0的完全不重合尚未核实。C0见过libero_all，后训练仅LIBERO-10。v3正式3278条和v4诊断只读保留；预留140例没有运行。

## 实际成本与推理

训练各7661分配GPU秒；合计4.2561 GPU小时。加配对smoke633秒、评测1553+1542秒，本轮实际19050秒 = 5.2917 GPU小时。包含加载、验证、保存与恢复，不是纯训练kernel时间；不含CPU和旧版本成本。用户已取消GPU小时软上限，仍遵守实际资源权限。

两组驻留策略8动作chunk中位延迟分别0.251072 / 0.251001秒；排除渲染、IPC和模型加载，包含首次prompt编码。父策略Torch峰值allocated均22000140800字节（约20.489GiB），不是整卡/渲染进程峰值。无在线教师。视频与大文件在共享存储，逐案例绝对路径见evaluation/by_case.csv。

终点离线：官方光学memory误差下降26.11%，光学/背景动作FM下降3.63%/4.50%，clean/video几乎相同。离线误差不是控制收益证据，也不证明已完全收敛。原始7个验证点及图见monitoring/actual_05000/；没有据闭环挑checkpoint。

## 下一项决定

固定当前两种配置和5000终点，独立从C0补训练seed1、2，使用同样的40个旧开发案例，复用seed0，不增加新教师/层/头/LR/权重。先执行每seed配对16步smoke与CPU审计，再四个独立完整训练和160条新增开发rollout。先检验这次OOD增益和clean损失能否重复，之后才决定是否值得锁定配置使用140预留案例。本条是下一阶段计划，不记作已运行。

## 证据入口

- evaluation/summary.json、by_case.csv、paired_cases.csv、success_rates.csv：80条主审计及原始配对。
- monitoring/completed_development/summary.json：60组clean/OOD起点比较与旧9失败子集。
- training5000_findings.md、monitoring/actual_05000/：完整训练与真实学习曲线。
- training_plan.json：259份冻结源；旧checkpoint/source/protocol/结果哈希均不修改。

图表由AI实际查看，human review=0；没有声称人工观看或语义失败机制。
