# 七类代表性环境：实际兼容检查汇总

7/7个环境通过，未加载策略或教师，0条新增策略rollout。首次失败及后续所有重试均保留；通过的案例复用，不为增加通过数重复运行。

| 类别 | 官方ID | 状态 | 来源GPU作业 |
|---|---:|---|---:|
|Background Textures|1|environment_passed_not_policy_success|7091330|
|Camera Viewpoints|683|environment_passed_not_policy_success|7090941|
|Language Instructions|1102|environment_passed_not_policy_success|7091330|
|Light Conditions|2246|environment_passed_not_policy_success|7091330|
|Objects Layout|1934|environment_passed_not_policy_success|7091416|
|Robot Initial States|290|environment_passed_not_policy_success|7091330|
|Sensor Noise|1485|environment_passed_not_policy_success|7090941|

同一固定案例使用官方初始状态第0行、seed7、10次noop；检查模型/状态维度、两相机RGB、8维proprio、官方语言及机器人配置。布局初始状态用变体文件reshape1×N，未偷换为基础任务第7/8行。

这是每类一个代表的环境检查，不证明2519个Long变体全部就绪，不是控制成功率或完整LIBERO-Plus。新尝试全部视为开发曝光。训练数据仍只有clean LIBERO-10。

全部四次环境作业（含错误）分配GPU 678秒；模型训练/只读表示诊断费用分开。

[逐例CSV](environment_compatibility.csv) · [全部来源与会计](environment_compatibility_summary.json)
