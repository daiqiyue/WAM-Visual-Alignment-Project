新增相机评测已全部150完成，使用原五个seed0/20k锁定checkpoint，严格核对同案例启动输入/RNG，不改模型/教师/动作协议。开发曝光和失败成本独立保留，不能将该子集当完整/未见Plus，也不能根据结果调参。[实际结果](completed_evaluation_findings.md)。

本次执行恢复不更改训练、动作协议、checkpoint或案例；原0动作中断保留，恢复同案例/随机数/严格起点hash，不把基础设施错误算策略失败。具体根因仍未知。[执行证据](recovery_startguard_20261116_v1/README.md)。

# 方法与执行映射

本目录不提出或训练新方法，只直接检验已训练cross_view等方法的相机OOD范围缺口。保留原v34五个独立C0/20k模型、native actor/readers/videoLoRA、同teacher-loss-only契约；没有Plus进入训练。

`inference.py`逐字使用原v34 build_runtime和v6严格load，再移除projector/teacher。`policy.py`继承原v7 Policy，只把配对canonical guard迁到新目录，IPC中无simulator destination时走原native路径。`render.py`的clean委托原v33渲染器，camera复用其状态guard/stepping并新增实际相机参数检查。`evaluate.py`继承已完成v42的原trial执行、随机数重置、恢复契约和失败分类，换成新固定模型/案例路径。没有动作头、采样或训练改变。

新20camera案例与10clean参考均row0/seed7；不能将旧row7/8 clean数值冒充本轮匹配参考。官方相机难度按任务内最低/最高分层，与其他类别难度不可直接横比。
