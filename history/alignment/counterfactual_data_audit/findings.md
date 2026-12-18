# 背景配对数据的CPU前置检查：尚不能直接使用原始状态

这是一个训练episode、一个原始任务文件的来源核对，不是新alignment训练或策略评测。当前v12策略、数据划分、动作归一化与输入协议没有变化。

按原v10字典序文件及最低合格训练episode规则，选stove/moka任务的LeRobot episode6（279帧，dataset task index3；不把它等同于评测任务序号）。实际扫描原文件50个demo，仅demo_1的前6个动作维度完整匹配。原始夹爪动作经(1−raw)/2转换为现有0/1数据编码后，全部279帧动作误差为0。第一轮直接7D匹配的负结果保留。这是离线来源编码对应，不是对原策略归一化的修复。

严格检验动作对应帧的机器人观察及±1偏移，未找到误差阈值内的完整对应。原始文件内部，obs/joint_states[j]与states[j+1]中的机器人7关节qpos完全相同；同序号不相同。官方本地create_dataset.py也先执行action再记录obs，保留前动作states。这是该源文件的具体时间对应证据，不自动推广到所有任务或LeRobot版本。

额外CPU运动学检查复用原XML，仅重新定位88个现有mesh/texture文件，没有渲染、物理时间推进、Torch或GPU。首版诊断误用了grip-site朝向，原生single_arm传感器实际取robot0_right_hand body朝向；原版源码/结果保留，修正另存native_kinematics.py及结果。这个诊断修正不影响任何原策略或训练，不算方法贡献。

修正后，原始观察正对照仍有最大位置残差0.381mm、旋转残差0.001595rad，没有达到严格阈值，不能将当前FK当作精确真值。直接原始state[action_index]相对LeRobot观察的位置RMS约5.157mm、旋转RMS约0.026354rad，夹爪最大差约13.626mm；±1状态候选也未通过。传感器刷新、模型版本或再生成过程等具体原因仍未确定，不能据此宣布原策略坐标/归一化存在错误。

**决定：不从这份原始状态直接构造“物理状态完全不变”的背景训练对。** 已缓存唯一动作候选的状态、机器人观察、XML、固定两相机三时刻及其±1图像，后续可继续检验原生再生成/重渲染一致性；当前没有生成或使用新训练pair、mask或教师目标。

实际CPU作业：6869869/37秒、6869937/29秒、6869980/23秒、6870006/11秒，共100 CPU分配秒、0 GPU秒。HTTP范围body合计18,686,572字节（17.82MiB），各probe64MiB硬上限；没有下载整个1.3GB文件或13.7GB数据集。后续动作数组从已有新缓存复用，候选状态/图片也已缓存。所有新资产在team共享data_provenance目录，代码/日志/报告在personal；原文件和失败记录不删除。

入口证据：join_result.json、transform_join_result.json、candidate_arrays_result.json、native_kinematics_result.json。原始HF revision固定f13aa24a3da8c43c7225569f28c562979fa0e35a；LeRobot来源与既有dataset_split_v3.json一致。没有人类审阅或闭环鲁棒性结论。

## 已缓存RGB的补充检查（CPU，无新下载）

复用预先固定的第69、139、208帧、两相机与raw observation偏移−1/0/+1，穷举identity/vertical/horizontal/both四种既定翻转，共72项指标全部保留于image_join_metrics.csv及image_join_result.json。同一episode的六个图像probe不是六条独立示范。

六个probe的最小MAE均出现在双轴翻转，但最佳时间偏移不一致，不能据此采用逐帧挑选的偏移。外部相机最小MAE为6.15–8.42/255，腕部为9.87–13.73/255；没有精确RGB匹配。raw是128×128，converted是256×256，比较使用固定双线性放大。压缩、重采样、物理轨迹或相机变化等原因不能由这些差值单独区分，也没有完成clean重渲染验证。因此仍不把raw states作为物理不变的背景配对训练来源，不修改原策略的翻转、时间或动作协议。

该补充只计算已有数组，GPU为0、下载为0、新训练对为0。下一项训练必须先有可靠配对来源，不能把动作完全对应当作状态与RGB完全对应。
