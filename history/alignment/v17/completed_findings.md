# v17 已完成：三 seed 的 memory 一致性对齐有有限正向信号，仍远未达到目标

四个新模型已完成独立 C0 的5000步训练和恢复终审；160条新增旧开发rollout全部完成并有效。旧seed0的80条只读复用，共240次执行。主审计6899876完成15秒，事前固定配对分析6899881完成8秒；四个评测GPU均COMPLETED、ExitCode0。不是排队结果或未运行脚本。

比较的是相同数据、增强、预算与主动作架构的增强对照与memory一致性对齐。发布C0见过libero_all，后训练只用LIBERO-10；Cosmos视频模型／原动作DiT基座冻结，更新各自rank8 LoRA及八个残差深度读取器。不是新S-VAM结果，也不是从头训练完整动作头或原AGRA完整复现。

| Group | Augmentation only | + Memory alignment | Difference |
|---|---:|---:|---:|
| Clean | 29/30 (96.7%) | 29/30 (96.7%) | +0.00 pp |
| OOD | 55/90 (61.1%) | 61/90 (67.8%) | +6.67 pp |
| Light | 26/30 (86.7%) | 27/30 (90.0%) | +3.33 pp |
| Background | 16/30 (53.3%) | 17/30 (56.7%) | +3.33 pp |
| Sensor | 13/30 (43.3%) | 17/30 (56.7%) | +13.33 pp |

| Training seed | Clean control / memory | OOD control / memory | OOD difference |
|---|---|---|---:|
| 0 | 10/10 (100.0%) / 9/10 (90.0%) | 18/30 (60.0%) / 21/30 (70.0%) | +10.00 pp |
| 1 | 9/10 (90.0%) / 10/10 (100.0%) | 18/30 (60.0%) / 20/30 (66.7%) | +6.67 pp |
| 2 | 10/10 (100.0%) / 10/10 (100.0%) | 19/30 (63.3%) / 20/30 (66.7%) | +3.33 pp |

三个seed的OOD差值均为正（+3、+2、+1个成功），比单seed证据更完整，但幅度有限。OOD有8个paired gains、2个losses；同一个plus_case020在三seed都是gain，是最可重复的单案例信号。该案例为task6白杯／布丁双物体任务，noise_39。Light和Background的其他变化跨seed不稳定。全部case与seed关系在evaluation/paired_analysis/case_seed_responses.csv，不只展示改善案例。

Clean的汇总分数相同，不等于逐案例行为相同：seed0损失clean_case009（微波炉），seed1改善clean_case006（白杯／布丁），seed2相同。此前seed0的clean损失没有在seed1／2重复，不能据此认定系统性clean崩坏或直接选择固定C0参照作为故障修复。

事前固定的交叉seed／task配对重采样给OOD差值的描述性2.5–97.5百分位为[-2.22,+16.67]pp，包含0；只有3seed，不能宣称校准的95%覆盖率或普遍显著性。40个case属于10个task-init组，重复训练seed不是新的物理示范。该开发集已多轮暴露，官方光学家族／强度已参与训练，不是完整LIBERO-Plus或未见家族／状态的正式测试。

Clean–OOD差距由35.56pp缩到28.89pp，全部6.67pp来自本次汇总OOD进步，非clean总分下降。但67.8%仍明显低于96.7%，用户要求的“接近clean”未实现。

六个模型共同失败8个case：四个背景纹理（013、019、022、028），四个传感器扰动（002、014、023、029）。旧9个共同失败子集中，对照0/27，memory4/27；没有全面解决困难场景。240条中的66个失败全部是真实520-step-limit，新增部分44个；基础设施错误0，没有为改善成绩重跑。已有固定录像显示部分目标选择／较早抓取与后续子任务问题，不足以把它们统一归因为单一表示机制。

所有120组同seed配对起点、160组跨seed案例起点严格相同，counter/cache/RNG/actions检查通过；policy RNG7。仅起点与随机数规则配对，闭环状态后续自然分歧。训练／验证划分、规范、checkpoint和视频哈希均保留。

完整训练与验证loss曲线见training5000_findings.md：未加权memory误差比对照低约26%，光学／背景动作FM低约3%／4%，但clean晚期曲线混合，不能把辅助拟合直接等同控制收益，也不自动续到10k／20k。

本轮新模型cohort38260GPU秒；独立只读表示诊断290秒单列一次，v17合计38550秒（10.7083GPU小时）。旧v16的19050秒另列，合计57600秒（16.0000小时），不是整个项目费用。并行GPU小时不能当墙钟小时。六组保留／最新delta checkpoint去重逻辑大小4131983138字节（3.848GiB），不含共用C0、数据和环境。

驻留策略8动作chunk的中位耗时各组0.250–0.260秒；父策略Torch峰值22000140800字节（20.489GiB），不含所有渲染／子进程的整卡内存，延迟不含加载／渲染／IPC。两组均无在线外部教师。

下一项执行决定：保留这一有限正向结果，不再重复同配方seed／旧v3-final，也不打开140预留。针对背景净改善仅1/30且四个背景case六组全失败，下一轮只增加已下载、冻结的Theia当前帧语义监督这一因素，在增强对照和memory设置上形成2×2对照；两个新增分支均独立从C0开始，不继承训练结果。先做真实native教师输入、patch位置、梯度与恢复门槛，权重只用预定训练窗口校准；不改Cosmos、主动作头或LR，不新增教师。当前帧监督刻意避开future latent汇聚RGB[2,4,6,8]的目标歧义，future动作输入与原视频目标保持；这是新改编，不称原AGRA完整复现。是否改善背景只是待检验假设。GPU小时无用户上限，仍按实际Slurm许可。

[英文结果图](/path/to/shared/assets/cosmos_visual_alignment/figures/v17_completed_development/paired_attempt0/clean_OOD_success.png)

证据入口：evaluation/summary.json、evaluation/by_case.csv、evaluation/paired_cases.csv、evaluation/paired_analysis/summary.json、evaluation/paired_analysis/report.md。新旧视频路径逐行列在by_case.csv；图由AI实际查看，human review=0。原v3/v4/v16全部证据保持不变。
