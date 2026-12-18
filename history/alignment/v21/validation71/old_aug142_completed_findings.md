# 原Aug基线的142窗口补测已实际通过

GPU6917349实际COMPLETED664秒；CPU6917350实际COMPLETED28秒并通过。固定旧v16 seed0/5,000 checkpoint，未重新训练或新增rollout。原20窗口全部313项标量精确一致；336张量严格恢复、验证后参数/RNG/模块模式/hooks/identity/version均保持。

142窗口来自全部71保留episode，复用原v20实际render与光学缓存；原Memory142亦已有结果直接复用。后训练308训练episode不变，C0此前见过libero_all，不能称71episode从未见过。

| Common metric | Original20 | Expanded142 |
|---|---:|---:|
| mean_action_loss | 0.02453925 | 0.05081258 |
| mean_photometric_action_loss | 0.05502651 | 0.06929703 |
| mean_official_optical_action_loss | 0.04523906 | 0.08652527 |
| mean_background_action_loss | 0.27236490 | 0.25394598 |
| mean_video_loss | 0.12206708 | 0.10368923 |
| mean_alignment_loss | 0.07734117 | 0.08322560 |

两列验证样本集合不同，不能把20→142数值差异称为模型时间退化，也不把142端点拼入20窗口学习曲线。三个新算端点中的旧Aug已完成，新v21两端点等待完整训练与恢复终审；固定全四格表尚未完成。

本次仅补齐缺失离线baseline。成功率仍是既有开发结果clean10/10、OOD18/30，不是新增控制结果。common-C0仅为表示诊断，不是原Aug训练目标。664秒计入本轮只读验证cohort一次，旧v16模型/原Memory142/旧数据不重复计费。

此前一次只读nvidia-smi观察命令正好遇到GPU作业正常结束，srun提示expired。该观察未启动模型/新GPU分配，真实模型作业COMPLETED0，错误记录在monitoring/completed_job_observer_query.json，不作为模型故障或重跑理由。
