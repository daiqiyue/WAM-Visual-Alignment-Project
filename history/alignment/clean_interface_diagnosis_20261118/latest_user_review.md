# Clean 退化：针对用户问题的复核

本次只读取已有源码、完成报告、实际动作审计和当前Slurm状态；没有新增训练提交、延长训练、GPU计算或rollout。不把历史已完成诊断称为本次新运行。

## 最强证据

同一none20k权重（SHA 908b2c731b1b68abd603928c18a9304c05d3736213ab5580c557f7b47ae89184），仅从learned32切回原生H17的784-token memory：clean由5/20恢复20/20，15例败转胜、0例胜转败；固定20验证窗口action FM由0.057978降至0.003233。零训练更新。参见v69_native_regression/findings.md与配对CSV。

原动作DiT熟悉的视觉输入被完整替换；不仅token数量改变，通道坐标、尺度及空间/时间路由也改变。旧32实现仍冻结约163.07M动作主体，只更新475136个Q/V LoRA，并非用户要求的完整随机动作头训练。旧warm基线也使用LoRA，故不能把LoRA单独认定为根因。视频前向含future-noise位置，不能称为没有未来token。

## 完整头及推理核验的边界

实际完整163548680参数训练和非零AdamW/RNG恢复已经通过。三组512步诊断的验证FM均下降，但按独立clean验证选定的固定输入参考头，20条有效clean rollout为0/20，全部520步超时；另外两组没有本轮闭环结果。小数据诊断不证明收敛，也不支持盲目续步。

原20k训练计数与参数更新、checkpoint恢复、动作归一化/位置/8步重规划、counter/cache/RNG、固定输入动作train/eval、去教师部署、保存首段动作重放均有实测。v81完整视频前向检查仅覆盖C0/none20k的4窗口、两噪声规则，未发现模式不一致；不外推所有代码绝无错误。v87有效20例实际起点字段精确、1300动作chunk finite且种子/counter正确。此前0动作基础设施错误单列，不用于解释恢复后的0/20。

## 基线与当前执行状态

原native7500三臂clean均20/20；旧32三臂none/current/future分别5/20、12/20、10/20。均是单seed、已暴露的20个clean开发案例，不能外推完整benchmark。接口恢复收益不是alignment收益。

复核时Slurm7164001/7164002/7164003仍在运行，7164004等待依赖；最新已写状态分别1000/700/1000步，三臂均覆盖308个clean训练episodes。这是已启动的v93新C0、保留784路径的独立预测读取实验，不是旧失败32续训；目前无新clean/OOD成功率。本次没有取消、重启、修改运行代码或增加更新预算。旧失败32不再加步数，新控制能力尚待实测，不能以资格检查或训练loss宣称已修复。

完整依据：[诊断汇总](../v87_input_recovery/clean_diagnosis_conclusion.md)、[原始接口审计](../v68_interface_audit/findings.md)、[原生恢复](../v69_native_regression/findings.md)、[当前独立实验](../v93_parallel_predictive_main/README.md)。
