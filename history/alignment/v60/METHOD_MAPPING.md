最新实际：16/512三组完全恢复与无教师native采样通过，真实参数差分证实注意力loss改变动作读取器及video LoRA；几何监督来自额外clean相机标定，不能伪称严格仅dataset字段。512只四窗口拟合，无控制收益证明；主训练未准入。

# 实现映射

`runtime.py`保留已验证cached C0视频与动作模块；只增加训练配置/clean相机标定元数据，无nn.Parameter。父v55/v56 metadata描述原bootstrap，真正本轮arm/系数由v60_*字段与本轮plan锁定。`update.py`保留原point/action/video目标，使用已实际GPU通过的v59.target构造loss-only几何图；捕获实际native block14/query3/T0external，不重新计算或修改native输出。uniform同mask同系数，point分支直接调用原v50 update。

`train.py`复用v55有限资格执行与所有state/RNG恢复，验证改为预先固定每任务一个heldout episode两窗口；protocol.json记录真实索引。point首16对旧v50 prefix精确比较。所有阶段独立C0，未来主训练未准入。`verify.py`独立CPU检查真实checkpoint/Slurm终态，并明确cachedteacher成本是0新增编码且payload逐项核验，不能声称与liveencoder重新逐一前向比较。

新增元数据范围为官方clean相机标定，不含Plus环境/图片/状态；不生成RGB、不假称物体或深度GT。未来姿态监督与旧视觉教师不可混称，控制改善尚未验证。
