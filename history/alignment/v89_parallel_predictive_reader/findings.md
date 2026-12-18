# 原生784主路径＋独立预测状态读取：完整C0核验完成

UTC 2026-11-18T23:16:34.565602+00:00。GPU7163163 COMPLETED0:0/250秒，独立CPU7163164 COMPLETED0:0/2秒；0优化器更新、0模拟器rollout、0新训练模型。原失败7163066的315GPU秒和全部源码/日志保留。本项总565GPU秒=0.15694小时，包含加载、采样和梯度，不是纯推理延迟。原CPU126秒、小长度修复CPU17秒、最终复核2秒另计。

## 改动与已有失败方法的区别

原生H17 784-token memory及原动作DiT仍保留；它本来就包含current/future-noise位置。本候选从同一次当前观察视频前向的H8/H17/H27获取信息，经现有PredictiveState生成32个512维状态。原动作query在八个cross-attention层各多读一条独立归一化attention分支，输出投影初始为零，在action attention response位置加入残差。没有用32状态替换原784memory，也没有拼接到原attention使softmax分母改变。

这与旧v36在video memory加语义投影不同：这里不要求语义状态直接落入原native视频坐标/幅度，也不会先在约130RMS的视频memory上作残差加法。action层仍可能有BF16舍入；没有证明精度是旧问题的原因，也没有放大gate或改精度。本方案是新改编，不称原ARPS/AGRA/S-VAM完整复现。

预测器13,786,624参数，八个reader共5,269,504参数，另有仅训练用监督头。两future组沿用near[2,4,6,8]与far[10,12,14,16]、两相机、每组每相机8query。它不是一个当前组和一个未来组。真实未来只作为冻结V-JEPA2标签进入loss，执行不需要教师，创新量加权W仍为0。

## 真实检查结果

- 四个预定clean训练窗口（episode190/frame12、197/19、253/7、181/40），0更新，原策略与新通道零输出下的**normalized四步BF16采样逐字节相同**；动作位置均0–7，采样后的RNG状态相同。
- 每窗32条（8层×4步）实际路由均读取原native784，和未改动参考序列长度逐项一致：**9=1proprio+8actions**。未来状态没有prepend到动作序列，action索引不变。
- 初始八个输出投影的action梯度L2均非零，范围0.000544–0.001285。零输出时action→states梯度为0，这是预期的初始化性质；不能声称所有模块初始已有动作梯度。
- 真实clean未来视觉loss→states梯度0.002842，→predictor为1.218807，→videoLoRA为0.000665849；有限非零。教师仅loss、编码不改变RNG，18clip实际编码约1.302秒、无教师磁盘cache。
- 在明确标注的合成非零output-weight fixture中，action→states梯度1.31486e-7、→predictor为7.53165e-5，有限非零。它不是已训练模型，更不是控制收益；videoLoRA也有action梯度，但原主路径本身即可提供，不能把该组梯度全归于新分支。
- 恢复新输出投影为零后，重新计算首窗完整视频/采样，再次逐字节复现原C0。原action模块（含原8reader）state_dict hash未变；没有独立逐tensor重hash整个视频基座，因此不把该hash核对扩成全基座检查。

这些证明接口在初始化保留原行为，以及视觉监督和动作梯度可到达预测器。没有证明蒸馏能拟合、验证能泛化、action会有效使用学到的内容，更没有新clean/OOD成功率。

## 保留的测试错误

首GPU7163066把query长度写成10，实际原生输入是1proprio+8action=9；报错前首窗的采样字节、RNG与action位置已通过。原运行没有保存query trace，原值不伪造为直接测量。错误属于新增probe断言，不是旧模型或新reader结构错误。

独立prefix_v2没有改reader.py或动作协议：CPU17秒先在真实vendor小block长度9通过，再在GPU记录原策略与候选每层每步的query长度，要求精确相同且为9。新GPU记录现在实际保存了这项证据。旧源码、失败、费用及历史状态均保留，没有用覆盖旧文件隐藏修复。

## 仍需完成与当前执行

独立v90已把该分支接入完整Runtime：复用原WarmRuntime动作归一化/采样及state处理，将原WarmHead、预测器和reader注册在同一策略；仅loss的state_heads仍独立，可在推理移除。none/current/future同结构，标签仅loss。原action基座仍冻结、LoRA可训练，**不是从头/完整训练action head**。

CPU7163309正在对这一完整wrapper作显式小fixture检查（真实PredictiveState＋fake小native）；它不代替真实C0 Runtime构造证明。整策略的非零optimizer恢复、部署counter/cache重置和真实训练仍未运行/未准入。当前不继续旧模型步数，不启动大训练或OOD。后续训练准入必须先验证新wrapper的共同初始化、真实恢复及去教师部署；不能把本次零更新检查当作完成训练。

Shared最后v88实测394,404,409,344B/400GB；本项仅少量元数据，没有新增policy checkpoint或全hidden缓存。旧结果不删除、不覆盖；GPU仅分配节点执行。C0见过libero_all，本检查图像/真实未来只取cleanLIBERO10训练episodes；验证集71episodes保持独立。

[独立CPU完成证明](/path/to/Conv_AI/alignment/v89_parallel_predictive_reader/execution_native_prefix_v2/CPU_GPU_verified.json) · [GPU原始结果](/path/to/shared/assets/cosmos_visual_alignment/v89_parallel_predictive_reader/prefix_v2/GPU_7163163/completed.json) · [固定修复计划](/path/to/Conv_AI/alignment/v89_parallel_predictive_reader/execution_native_prefix_v2/GPU_plan.json) · [测试错误范围](/path/to/Conv_AI/alignment/v89_parallel_predictive_reader/execution_native_prefix_v2/failure_scope.json) · [完整策略接入](/path/to/Conv_AI/alignment/v90_parallel_predictive_policy/README.md)。
