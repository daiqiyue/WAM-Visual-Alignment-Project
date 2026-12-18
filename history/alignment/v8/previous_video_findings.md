# v7已有开发录像的补充诊断

本页读取已完成v7的12段录像：全部两类翻转案例，以及按任务索引确定的一个
共同背景成功/失败案例。CPU作业6857400完成，28CPU秒，新增GPU计算和rollout
均为0。每100步的固定截图已由AI视觉检查；没有声称人类审阅或逐帧人工标注。
选择规则、原视频哈希与实际帧索引保存在evidence/previous_video_review_plan.json
和evidence/previous_video_contacts.json。该诊断使用已暴露开发结果，不能提供
独立泛化证据。完整120条结果仍以v7原表为准。
本页“无对齐”指v7 warm_baseline的2000步checkpoint。

|案例|任务/扰动|无对齐|DINOv2|Theia|固定帧中可见的过程|
|---|---|---:|---:|---:|---|
|clean_case009|task9，杯子放入微波炉并关门|成功，245步|失败，520步|失败，520步|三个策略开始均接近目标杯；对齐策略后期杯子仍在微波炉外，搬运/放入阶段出现分歧|
|plus_case005|task1，cream cheese/butter入篮；zoom blur10|失败，520步|成功，327步|成功，241步|外部相机明显径向模糊，腕部画面可辨物体；基线后期腕部视野有牛奶盒等物体遮挡，两教师策略更早获得环境成功判定|
|plus_case001|task0，两罐汤入篮；背景纹理|成功，233步|成功，235步|成功，231步|三者在更换桌面纹理后仍执行取放阶段，环境均判成功|
|plus_case007|task2，开炉并放摩卡壶；背景纹理|失败，520步|失败，520步|失败，520步|约200步已见红色炉盘；所选后期帧中壶仍在桌面区域，任务后半段未完成|

这些观察支持分开检查接近、抓取、转移和放置阶段。它们没有证明收益/退化来自
语义教师、未来监督或特定注意力变化。固定稀疏帧不能确定完整接触顺序、某物体
是否曾短暂被抬起，或根本故障原因。后续物理状态随动作分歧，不是全程同状态
干预。录像保存的是动作前观察，成功判定以环境记录为准。

![clean翻转](video_review/clean_case009.png)
![sensor翻转](video_review/plus_case005.png)
![背景成功](video_review/plus_case001.png)
![背景失败](video_review/plus_case007.png)

## Sensor Noise的具体操作

官方固定源码env_wrapper.py的step/reset分支只修改agentview_image：noise编号
1–10是motion blur，11–20是Gaussian blur，21–30是zoom blur，31–40是fog，
41–50是glass blur；每组severity1–10。源码哈希和版本见
evidence/sensor_coverage_audit.json。Gaussian blur不是加性Gaussian noise。

v7的10个开发Sensor Noise案例实际包括：

|操作|无对齐|DINOv2|Theia|
|---|---:|---:|---:|
|Gaussian blur|0/1|0/1|0/1|
|Zoom blur|2/3|3/3|3/3|
|Fog|1/5|1/5|1/5|
|Glass blur|0/1|0/1|0/1|
|Motion blur|unavailable（没有此类案例）|unavailable|unavailable|

这是看过开发结果后的操作级拆分，不是预注册显著性分析；重复任务/seed和少量
案例不能当独立大量样本。逐案例操作和计数见v7_sensor_success_by_type.csv与
evidence/v7_sensor_corruption_types.json。唯一Sensor Noise增益发生在zoom blur
的task1案例；不能据此说其他模糊/雾化也获益。

## 对当前v8的意义

当前v8使用两相机各自的颜色变化和加性Gaussian noise。它提供通用视觉一致性
检验，没有覆盖官方Sensor Noise的完整操作族与单外部相机作用范围，也没有
直接替换背景纹理。不能把它叫作LIBERO-Plus精确域随机化。
这是固定通用增强与评测操作之间的覆盖差异，不是已证实的训练代码错误。

本轮保留已锁定的两组2000步设计，完成后用匹配增强对照区分增强与一致性项。
若仍有明显传感器缺口，才考虑独立、匹配对照的corruption-aware augmentation
实验，单独记录输入分布变化；不把改善都归于alignment，也不宣称对这些已知
增强类型做了完全未见类型的OOD泛化。本页未修改训练源、模型或评测清单。

## 已有clean/Plus初态配对

CPU读取v7 warm_baseline保存记录：30/30对同任务/初始化编号/种子案例在十步
warmup后的initial_sim_state逐元素完全相同，proprio哈希也30/30相同。
证据:evidence/v7_cross_suite_initial_pairing.json；新增策略执行为0。

无对齐clean100%、OOD50%，差50个百分点；两教师均clean90%、OOD53.3%，
差36.7个百分点。差距缩小13.3个百分点中，10个百分点来自clean降低，只有
3.3个百分点来自OOD增加，不能据此认为达到鲁棒性目标。10条真实clean轨迹
在三类别间复用作参考，不是30条独立clean轨迹。分解见
evidence/v7_gap_decomposition.json。

所有30个Plus案例的外部图像哈希与clean不同。Sensor Noise中腕部原始哈希
只有6/10相同，另外4例是plus_case008、011、026、029。源码noise分支仅修改
agentview_image的事实不变，但不能据此宣称跨两个环境包的完整观察差别都只
来自该分支。现有哈希不能量化4例差异幅度或确定原因，没有把它认定为噪声
作用到腕部或策略代码错误。起始物理状态相同也不证明两套件所有visual/model
配置完全相同；后续轨迹仍随各自动作分歧。
