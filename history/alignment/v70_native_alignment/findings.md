# 原生密集接口 V-JEPA2 读出预检完成

策略参数始终冻结；仅在512个clean训练窗口、308个训练episodes上拟合一次loss-only线性ridge读出头。验证使用独立71个episodes的142固定窗口。没有新增策略训练或闭环评测；不是新方法控制收益。

| 时间 / 相机 | 读出MSE | 读出cosine | 重复当前真实教师MSE / cosine | 重复预测当前MSE |
|---|---:|---:|---:|---:|
| current / external | 0.512484 | 0.738953 | unavailable | unavailable |
| current / wrist | 0.656932 | 0.632547 | unavailable | unavailable |
| near_future / external | 0.336138 | 0.808295 | 0.301649 / 0.850903 | 0.339841 |
| near_future / wrist | 0.410245 | 0.730006 | 0.438177 / 0.771673 | 0.416602 |

近未来读出相对“重复预测当前”MSE只稍低；相对“重复真实当前教师”，外部视角MSE更差、腕部MSE较低，但两视角cosine均更低。未来变化读出的MSE两视角均差于零变化参照：external 0.349753 vs 0.301649；wrist 0.506234 vs 0.438177。这不证明未来无信息，也不支持未经验证便声称未来动态已学好。

原生H17的T0/T1各双相机14×14网格，用官方教师resize292/center-crop256对应的8×8位置读出；T1对应真实RGB组[2,4,6,8]。冻结V-JEPA2只进监督，不进入actor。动作仍读取784原生token，teacher和projector不成为新推理输入。没有动作创新量加权。

实际梯度检查通过：动作loss到第一个真实memory的梯度范数3.8760e-6，future loss到同一memory 2.7614e-4，到video LoRA 1.1001e-2。这些来自不同loss的单一固定样本，不能据此定新loss权重或声称控制收益。全部策略权重哈希和拟合前后物理动作一致；0策略优化器更新。

第一次GPU7153317完成读出头拟合，随后grid_sample CUDA反向与确定性模式冲突，作业失败，原日志和头保留。独立恢复7153885复用同一头，以等价固定双线性矩阵采样补测142窗和梯度；确定性CUDA保持开启，前向与原grid_sample最大差5.7817e-6，检查通过。未重拟合，未关闭确定性，未覆盖旧结果。原ridge正则具体标量未落盘，记unavailable；固定规则是0.001×mean(diag(XTX))，不能把规则当作已保存的标量。

GPU分配：原失败作业860秒、恢复390秒，共1250秒（0.3472 GPU小时）。原教师编码总计时未保存，unavailable；恢复阶段编码2574个clip、26.596秒，仅代表恢复范围。辅助头拟合不等于策略训练，后续原生memory对齐策略仍not run。

[完整验证与梯度证据](readout_completed.json) · [汇总](readout_summary.json) · [保留的原错误](readout_failed.json) · [独立确定性修复](recovery_det_v1/GPU_sampler_verified.json)。C0发布前见过libero_all；本项目后训练和本次读出仅clean LIBERO10。
