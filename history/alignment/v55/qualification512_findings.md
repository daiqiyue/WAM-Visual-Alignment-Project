# 三组512更新：机制通过，但新增位置目标只学到很弱信号

三组均从独立相同C0重新开始，全部GPU及独立CPU恢复已完成。只训练4个clean窗口/4个episodes，验证20窗/10个独立post-training验证episodes；C0发布模型见过libero_all。不能把512个更新或每观察4次原生动作噪声抽样当512/2048个独立示范。

所有初始读出逐元素相同；每组340参数/optimizer/RNG/下一更新/无教师与projector原生采样通过。全1536训练原始点与0/256/512读出均保留，8面板已实际AI查看，无人类审阅声明。

| 条件 | 训练动作FM512 | 验证动作FM512 | 相对point验证动作FM | 训练motion-KL：0→512 | 验证motion-KL512 |
|---|---:|---:|---:|---|---:|
| point_control | 0.000764480 | 0.002120411 | +0.000% | 1.808632→1.818758 | 1.496271 |
| uniform_attention | 0.000754757 | 0.002115347 | -0.239% | 1.808632→1.801197 | 1.487656 |
| motion_attention | 0.000757467 | 0.002122849 | +0.115% | 1.808632→1.797399 | 1.487417 |

point特征目标在验证集从0.99348降到约0.74891，三种条件几乎一致。动作训练读出改善，但20窗heldout均比自身C0高约12%，符合这次4窗口拟合泛化不足；不称主训练退化或已收敛。

motion目标自身训练KL只从1.80863到1.79740，下降约0.62%；验证motion-KL与uniform条件非常接近（1.48742 vs1.48766）。当前没有新增语义位置目标优于均匀位置正则的证据。梯度与checkpoint差已确认作用到真实策略，不能只怪独立projector；也不能把微小KL下降称OOD收益。

绘图首次提交因Slurm已清理completed7107119的controller记录而返回Job dependency problem；sacct及实际proof核对后只保留仍在队列的第三CPU依赖，原失败记录保留。模型/训练/案例/指标未改变，没有重训。CPU7107889完成176秒。

下一步：在新v56目录实现一次两条件的完整clean数据20k试验，motion与uniform独立从C0开始，原point20k和无对齐20k作为已有匹配参考。保持教师、层、head、LR、lambda与动作协议不变；308训练episodes、71独立验证episodes/142固定窗。当前结果只支持做这个全数据检验，不支持宣布方法有收益。新主训练执行器/CPU预检/缓存hit和实际前16复现尚需完成；当前没有v56 GPU训练，不把计划当已执行。

[全部真实曲线](learning512_v1/results/curves.png) · [全原始点与固定读出](learning512_v1/results/summary.json) · [所有参数差](diagnostics16/result.json) · [旧缓存接口测试范围](cache_interface/README.md)。
