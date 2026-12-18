# 本轮已完成（核对UTC 2026-11-18T03:12:56.959566+00:00）

completed：三个同结构分支分别完成20,000次优化器更新；12个5k分段均有独立CPU核验，各覆盖308训练episodes、17,788个不同窗口。固定142个窗口、71个独立验证episodes的完整曲线已保存。完整C0资格、保存恢复与无教师部署检查均通过。

completed：固定20k端点、各140条开发评测，共420条有效rollout。逐条CSV独立复核：无重复arm/case、每组一个checkpoint，成功数与汇总一致；汇总SHA与完成凭据一致。Slurm抽查主训练终点、评测和CPU绘图/控制作业均COMPLETED 0:0。

| 设置 | Clean | 光照 | 背景 | 传感器噪声 | OOD合计 |
|---|---|---|---|---|---|
| 同结构无对齐 | 25.0% (5/20) | 15.0% (6/40) | 0.0% (0/40) | 10.0% (4/40) | 8.3% (10/120) |
| V-JEPA2当前监督 | 60.0% (12/20) | 20.0% (8/40) | 2.5% (1/40) | 27.5% (11/40) | 16.7% (20/120) |
| V-JEPA2未来监督 | 50.0% (10/20) | 2.5% (1/40) | 0.0% (0/40) | 32.5% (13/40) | 11.7% (14/120) |

三组共用C0和新模块初始化、数据、原动作DiT、32状态必经输入、优化器及预算；none是本轮新接口的匹配对照，不是原生DiT4DiT/C0。训练仅clean LIBERO10；C0发布前见过libero_all。动作创新量权重0。执行不运行教师。

future相对current：clean少2例；OOD净少6例（4赢/10输），光照少7例，背景少1例，传感器多2例。相对none的OOD净多4例不足以证明未来监督特有收益，因为current更好。这只是一个seed、已暴露Long/10对应三视觉类开发子集，不是完整/未见LIBERO-Plus。

验证动作FM loss（0→20k）：none 0.601351→0.063508；current 0.601351→0.060541；future 0.601351→0.061814。辅助表示loss：current 2.963012→1.322597；future 2.659938→1.638004；目标不同，不能按loss大小直接排名。下降不能替代控制效果。

下一步决定：不自动加步数或进入多seed。先保留负结果；新接口连clean也偏低，后续若继续，应先诊断其控制表现，再决定是否有依据扩展未来监督。本次进度检查没有提交新训练/评测。

[完成凭据](evaluation_completion.json) · [结果](evaluation_findings.md) · [逐案例与录像路径](results/rollouts.csv) · [曲线](/path/to/shared/assets/cosmos_visual_alignment/v67_arps/learning_complete/learning_curves.png)

---

以下保留旧状态快照，不能当作当前进度。

# 最新真实状态（UTC 2026-11-17T07:19:15.160951+00:00）

completed：V-JEPA2锁定权重和严格加载、真实4帧GPU/CPU精度检查、512clean训练窗口/308episodes统计；完整C0只读校准；三组各16真实更新/391trainable张量/optimizer/RNG恢复、原动作位置/无teacher与heads采样；独立CPU核验与共同初始化/第一步native损失一致。部署7131752进一步通过严格加载、physical action重复、Policy IPC与counter/cache重置。[实际完整资格](qualification_all_verified.json) · [部署](deployment_verified.json)。

running：三组主训练已经实际更新，且首16条与各自资格逐项精确相同。读取时none/current/future分别450/287/266条。各从相同C0重新起步，不继承16资格。预锁各20k/5k分段；batch1/accum1，新模块1e-4、nativevideo/actionLoRA1e-5。λ0.20851860894140595共用，动作创新量权重0。

planned：全部三个20k端点和CPU核验后，各140相同开发例（20clean+120光照/背景/传感器），共420。闭环新成绩当前为空。首20基础设施检查完成后自动执行其余120，和成功率无关；真实策略失败不重跑。新loss曲线CPU7131875依赖三组训练完成。

Shared最新完整成功测量377,679,241,216B（377.679GB），时间2026-11-17T07:10:59.854377+00:00；400GB硬上限。初始375.515GB加本轮15GB预留的条件总量390.515GB，非实测峰值保证；保存和评测前继续全目录检查。旧结果/权重保留，无公开上传。所有大资产在Shared，源代码小记录在personal。

[原始进度证据](main_started_verified.json) · [执行器动态状态](pipeline_status.json) · [GPU/CPU作业](jobs.json) · [已结束GPU检查成本](completed_GPU_tests_cost.json)。当前主训练未完成、420新rollout尚未运行，不能报告新成功率。

本次进度检查完整Shared扫描（UTC 2026-11-18T03:13:30.181932+00:00）：382,494,173,184 B = 382.494 GB / 400 GB，exit0；剩余17.506 GB。[测量](progress_storage_verified.json)。
