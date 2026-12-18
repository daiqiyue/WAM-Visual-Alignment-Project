# 当前：原两项0动作infra失败已保留，严格恢复正在运行

[实际诊断和恢复状态](../v87_input_recovery/README.md)。尚无有效rollout成功率，原始planned/running记录为历史快照。

# 固定20条clean开发闭环：已启动，尚未完成

UTC 2026-11-18T22:06:20.845067+00:00。GPU7162520/7162521已实际RUNNING，CPU7162522仅afterok等待；运行不计完成。

候选fixed_nonhead_reference（163,548,680完整参数头，非动作模块冻结）512步checkpoint，按独立clean最终验证FM最小选择，规则与清单在查看任何新rollout前锁定。原v86三组均完整保留，不用OOD/v3final成绩选模型。

案例完整复用原v80的20个clean开发案例：10任务×初始化7/8各一个。原canonical raw物理状态与warmup后sim/RGB/wrist/proprio/instruction hash均严格检验；H100+platinum8462y+ CPU；原520-step/8action协议，trial counter/cache/RNG reset与7+i/8+i噪声规则保留。有效step-limit失败不重跑，infra失败单列并保留源码/日志。

只是20case已暴露开发子集，不是完整LIBERO10 benchmark，更不是Plus评测。当前不新增OOD，不增加训练步数，不重跑v3/v4/v80模型或结果。新视频和metadata仅存课程Shared的v87_clean_control，模型读取不改写。

[锁定案例/模型/源码](plan.json) · [实际作业](execution.json)。逐shard状态在evaluation/shard0和shard1；最终completed.json由独立CPU产生，未产生前不报告成功率。
