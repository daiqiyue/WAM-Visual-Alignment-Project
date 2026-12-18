# v25 逆衰减域对抗：固定5000训练已完成

真实训练GPU6944189 COMPLETED，分配7785秒（2.1625 GPU小时）；CPU6944190通过终审。训练内部耗时7600.03秒和分配GPU秒不是同一口径，费用使用7785秒。新方法资格GPU6943289的573秒另计，当前本方法训练+资格共8358秒；新闭环和142验证仍在进行，不在此冒充完成费用。

独立从发布C0初始化，保留原动作expert主体，仅相同video/action LoRA与八层reader更新；训练分类器额外6张量，完整恢复342张量及双optimizer/RNG，执行前移除分类器后保留336部署张量，native动作一致性通过。C0见过libero_all；本项目后训练只LIBERO-10。

唯一预定因素是GRL系数在原1000步ramp之后乘min(1,1000/step)，终点约0.02；教师、动作头、学习率、数据、动作与视频目标均未改。首次16步/1000步的匹配证明有独立旧记录；本次完整训练证明是恢复342参数/双optimizer/RNG及native动作，不把通用phase标记中的false当作新的资格失败，也不声称重做零系数测试。

CPU6947030已对全5000次实际记录逐条检查sample/task/episode/augmentation/视频loss有效标记，均与Aug、Uniform和固定DANN相同。覆盖308训练episode、1987不同窗口，背景2509次、官方光学2491次；不把配对两视角/噪声当独立示范。71个episode隔离验证集不变。

| 同5000步参照 | Clean action FM | 背景 action FM | 官方光学 action FM | Video FM |
|---|---:|---:|---:|---:|
| background_aug | -2.873% | -0.297% | -9.342% | +0.186% |
| uniform_memory | -3.585% | +4.625% | -5.682% | +0.177% |
| DANN_fixed0p1 | +0.791% | -17.486% | -6.364% | -3.023% |

负数为离线FM更低，不是成功率。相对原固定DANN，衰减避免了后期背景FM反弹；相对Uniform背景终点仍高4.625%。不据此延长训练、改参数或挑早期checkpoint。后期验证仍有下降也不能单独证明增加更新会改善控制。

三个真实图已AI查看：公共验证七个实测点、5000 raw action/domain损失与GRL系数、域分类验证。背景/光学balanced domain accuracy终点0.975/0.9，仍可被这个读出区分。photometric balanced accuracy0.5由clean1与photo0组合而来，CE约1.895，不能称随机/不变性；photometric不是本轮直接训练的BG/官方光学家族。

固定5000 checkpoint SHA256：5e4c465f4bb893a0780020bdc8e424676d1250bebafad40ad42c3ef419183289。评测绑定已核实确为domain_adversarial_decay，不按遗留Slurm作业名判断模型。

后续实际作业：native40 GPU6946962–6946965与CPU6946966；142窗口GPU6946975、CPU6946976；对固定DANN主配对CPU6946977；全部40抽帧CPU6946980。当前为running/pending，成功率unavailable。全部是真实已暴露开发集，不动v3final或140预留，不扩seed。

[完整曲线](analysis/evidence/final5000_CPU_6944543/learning_progress.md)；[真实恢复终审](evidence/full_admission.json)；[完整输入审计](analysis/evidence/full5000_input_audit.json)。
