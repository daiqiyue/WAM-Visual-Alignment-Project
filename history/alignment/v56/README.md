# 两条件动作读取位置对齐：完整clean数据20k主实验

[冻结科学配置](execution_plan.json) · [实际作业](jobs.json) · [训练实时状态](controller_status.json) · [预锁评测流程](closedloop/README.md)。

训练两组独立C0：`uniform_attention`与`motion_attention`。保留原生pretrained动作expert及其LoRA/8路reader、Cosmos视频Q/V LoRA、H17 point监督0.1，以及原action/video FM；额外attention KL系数固定0.00032764076018989034。唯一实验因素是均匀位置目标与clean Theia特征变化位置目标，保留相同motion/future有效mask。不是RGB数据增强，不将LIBERO-Plus环境或画面加入训练，不继承512测试参数。

使用全部308个合格clean训练episodes，71独立post-training验证episodes/142固定窗，20k确定性覆盖17788不同窗口。C0发布模型见过libero_all。每个观察的4次原生动作噪声抽样不是4个独立示范。

动作真实读取的native block14/crossroute7（H17 base+H27 residual），offset2对应state前缀后的query3；只监督T0 external196格位置分布。原future noise tokens、两相机、action PE、归一化、8步chunk和4Euler保持不变。教师真实未来RGB+2只生成loss目标，绝不进入动作输入。

Theia64024个目标缓存已存在，使用只读RAM64接口，每次miss核对RGB SHA、teacher身份、BF16 shape/dtype与finite，0额外编码/feature写入。CPU7108472完成215秒，新增cache-hit禁止文件读取与RNG检查通过，旧对照20k checkpoint/C0初始化实际核对通过。两组主训练各自前16的action/point/video/attention loss和grad_norm已精确复现liveencoder资格结果，证明缓存传输未改变该训练前缀。

读取时两组都已超过1000次真实更新：uniform GPU7108505、motion GPU7108507实际RUNNING；尚未5000段完整收尾或20k完成。每5k锁定checkpoint并由独立CPU核对全部340参数、optimizer/RNG和下一更新，之后原生采样移除teacher/projector再测试。

Slurm拒绝在线延长已提交任务，两组初始3h GPU均保留运行。仅替换本项目CPU跟进器为7109058，后续新训练段通过CLI申请4h（仍在允许范围内），接续7109125。原CPU作业与TimeLimit拒绝记录保留，无其他项目修改、无GPU重复或从头重训。当前若真的TIMEOUT，必须先核对实际终态和最后完整checkpoint，再在新attempt恢复optimizer/RNG，不因观察超时重启。[资源执行修订](resource_extension_v2/plan.json)。

两组各20k及独立CPU完成后，评测执行器才绑定实际checkpoint SHA；每组固定140个已暴露开发案例，复用280旧匹配对照。GPU严格恢复/移除teacher与projector/原生Policy-IPC等价必须在首个trial之前通过；首20的基础设施通过后其余120不按成功率筛选。只开发用三视觉类别Long子集，不是完整LIBERO-Plus或未见最终测试。当前新v56 rollout0。

共享最近实际367.727GB/400GB；原固定在途加本试验3GB预留的条件情景388.682GB，不是未来峰值保证。每次保存/每个trial前继续全目录检查，旧结果/checkpoint不删。代码及小日志在personal，模型和视频在Shared。

成本必须分开：本轮cached目标额外编码0，不代表历史Theia目标生成成本为0；旧PatchTeacher没有单独编码计时，历史纯生成GPU成本unavailable，不能拿整体训练时间代替。
