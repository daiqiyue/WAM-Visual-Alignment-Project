# Cosmos visual alignment v4：已完成结果的机制诊断

生成时间 UTC 2026-10-28T02:32:53.407205+00:00。本轮完成了 CPU 结果整理、固定录像审阅、30组同状态配对重放和5项串行模型诊断；没有重跑 v3 final，没有新增策略训练。所有锁定 v3 文件哈希复核通过。

## 1. 保留 v3 的正式结论

21个训练模型、22个策略/参考、3278条完整有效评测均已完成；18/22只是历史快照。具体每seed新clean50例、旧paired-clean10例、Plus89例，以及六个预定比较和事后敏感性检查，见[既有结果摘要](concise_v3_findings.md)。C0只运行一次，发布预训练见过libero_all，后训练仅LIBERO-10。

AGRA vs continued 的Plus宏差为+4.07pp，预定条件区间[1.11,7.41]；三个训练seed均为正，但事后任务sign-flip p=0.0625，六比较Holm p=0.375。vs frozen为+1.85pp，区间[-0.37,4.07]。因此是固定Long视觉子集的有限正向信号，不能宣称已确认的普遍显著收益。S-VAM vs同结构对照+1.85pp、Robust vs query对照−2.22pp，区间均跨0。

## 2. AGRA改善哪些例子，哪些例子反而失败

完整列出40对Plus discordant：vs continued16赢/5输，vs frozen12赢/7输。不是只看获胜案例。另有[全部13对clean差异](clean_discordant_cases.csv)：新clean vs continued3赢/0输、vs frozen8赢/0输；旧paired-clean vs continued1赢/1输、vs frozen无差异。这些clean行只补全既有结果清单，未新增录像抽样或策略执行；不混入OOD胜负。Plus分类计数：

|匹配对照|类别|AGRA赢|AGRA输|
|---|---|---:|---:|
|frozen_video_baseline|Background Textures|1|1|
|frozen_video_baseline|Light Conditions|7|3|
|frozen_video_baseline|Sensor Noise|4|3|
|continued_baseline|Background Textures|2|0|
|continued_baseline|Light Conditions|8|3|
|continued_baseline|Sensor Noise|6|2|

各任务的全部discordant计数（同一任务/变体跨seed不当成新任务）：

|任务|vs continued赢/输|vs frozen赢/输|
|---|---:|---:|
|KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it|4/0|2/1|
|KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it|3/2|3/1|
|KITCHEN_SCENE8_put_both_moka_pots_on_the_stove|1/1|2/0|
|LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket|1/0|1/0|
|LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate|1/1|1/2|
|LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate|2/0|1/2|
|STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy|4/1|2/1|

预先固定的16对胜负录像（每个对照8对，按类别/方向确定性分层）中，9对在放置、4对在搬运出现最早可清楚判断的抽样差异，3对不确定。没有证据表明这些差异普遍来自最初目标识别。示例：[书放入收纳盒的AGRA获胜](review_gallery/review02.png)、[微波炉门口搬运的AGRA失败](review_gallery/review06.png)、[同一微波炉变体换seed后胜负反转](review_gallery/review11.png)。失败与反转均保留。抽帧间隔限制了接触/释放判断；未声称逐帧定位首个分歧。

## 3. 同状态诊断：略稳定的当前表示，不足以证明未来收益

仅用旧开发集10任务×3扰动，在固定任务阶段复用已有C0执行动作重放。所有30对在RGB offsets0/2/4/6/8的完整物理状态、本体状态、相机位置/朝向/焦距最大差均为0，指令相同。模型诊断使用seed0权重、相同视频/动作噪声、dtype和预处理。不是比较已经因策略分歧而不同的物理状态。

原生动作路径仍为当前观测条件+未来Gaussian latent，两个时间组、两相机、784tokens；动作读取post-block17全部memory，AGRA监督post-block8，目标RGB offsets[0,2]。future token存在不等于已经学会有用未来。

背景扰动的实际动作路径指标（10配对，均值）：

|模型|p8当前外/腕cos|p17当前外/腕cos|p17未来外/腕cos|归一化平移RMS差|执行平移RMS差|执行旋转RMS差|夹爪分歧/80|
|---|---|---|---|---:|---:|---:|---:|
|frozen_video_baseline|0.70550/0.75600|0.80483/0.83773|0.98295/0.97900|0.10658|0.09992|0.01498|0|
|continued_baseline|0.70878/0.75882|0.80787/0.84010|0.98316/0.97929|0.10662|0.09995|0.01491|0|
|agra_cosmos|0.71214/0.76736|0.80931/0.84613|0.98399/0.98071|0.10722|0.10052|0.01490|0|

执行平移/旋转是实际控制命令单位，不能当作机械臂实际位移米/角度。原始归一化动作和裁剪、反归一化、夹爪离散后的命令分别记录。AGRA当前表示略稳定，但背景执行动作差没有更小；未来token高cos也可能受固定共享噪声影响。所有类别、两层、两时间、两相机的cos、空间中心化cos和相对L2，以及匹配差值，均在mechanism_diagnostics.json。

教师自身稳定性（clean/扰动patch cosine；当前外/腕）：

|类别|DINOv2外部|DINOv2腕部|
|---|---:|---:|
|Background Textures|0.82788|0.77425|
|Light Conditions|0.96085|0.94693|
|Sensor Noise|0.61338|1.00000|

教师不是严格不变的语义金标准；背景纹理本身会改变patch特征。传感器扰动仅影响外部相机时，腕部教师cos=1也符合输入未改变。

20个自然验证窗口/10独立episode的AGRA目标读出：

|时间/相机|projector对真实目标cos|复制当前教师对目标cos|
|---|---:|---:|
|current_external|0.71907|1.00000|
|current_wrist|0.68675|1.00000|
|future_external|0.70056|0.95833|
|future_wrist|0.67015|0.86197|

4个预定训练窗口，分别按392有效tokens平均的未来/当前对齐梯度范数比范围1.33–3.85。未来/动作梯度cos范围-0.182–0.139，并非一致冲突。原loss总权重0.1，每组贡献一半；乘0.05后未来/动作梯度范数比0.023–0.563。这些还不含视频目标、Adam预条件和裁剪，且动作模型为eval诊断，不能直接解释为训练更新占比。对齐梯度确实到达动作读取路径上的视频LoRA，并非仅训练被丢弃的projector。

结论：当前表示稳定性有小幅描述性改善；没有证据显示未来读出优于复制当前，也没有因果消融能区分当前监督与未来监督的贡献。不能断言AGRA收益来自未来预测，也不能把较大未加权梯度当作已证明的未来目标伤害。

![AGRA同状态诊断](figures/agra_same_state.png)

## 4. 共同背景失败：表现多样，机制尚未确认

70个“相同训练seed下全部7设置都失败”的背景组；30个背景变体中22个被全部21个模型失败。预先固定10例、每任务1例，录像展示AGRA/continued/frozen三条代表轨迹；未声称逐一目视全部7设置。5例在闭合/接触阶段无进展，2例接近停滞，1例搬运不成，2例拿起了明确的干扰牛奶盒。后两例是可观察到的目标物操作错误，不等于证明内部感知或语言模块哪一个出错。

纹理变化既有近黑桌面，也有高频大理石、亮色噪纹；一些目标仍高对比清楚可见，另一些小物体轮廓/颜色分离降低。不能认定所有共同失败都是对象看不见，也不能认定全部都是attention shortcut。教师和WAM特征在背景下都变化明显，是相关证据，尚非故障因果定位。没有做attention干预、额外控制成功率或真人标注。

完整[审阅表](paired_case_review.csv)、[固定图库](review_gallery/index.html)记录可见性、行为阶段、不确定性和来源。26例均为agent-assisted，0例human confirmed；84行未选中审阅的记录保持未审阅，不能用固定少量抽样估计全体失败类型比例。

## 5. S-VAM：确实学会目标，也有未来读取，但贡献弱

复用原验证：生成目标语义/几何MSE0.24148/0.43979，优于复制当前0.34576/0.70103；这些不是本轮重做的进展。330个自生成目标、近黑失败样本和原训练均保留。当前在线DINOv2/DA3参考作为decoupler输入，教师目标始终来自相同噪声轨迹生成视频，没有用真实未来替换。

本轮只干预未来T1–4，保留T0、另一分支和原视频；每个未来时间/视角RMS匹配。20验证窗口的融合与重合：

|来源/指标|均值|
|---|---:|
|融合线性输入贡献RMS：raw_video|38.370458|
|融合线性输入贡献RMS：predicted_semantic|0.197688|
|融合线性输入贡献RMS：predicted_geometry|0.604951|
|融合残差/原视频RMS|0.0003372|
|semantic未来vs预测当前cos|0.96727|
|semantic未来vs在线当前参考cos|0.83341|
|geometry未来vs预测当前cos|0.98251|
|geometry未来vs在线当前参考cos|0.89205|

|未来分支|替换|执行平移RMS变化|非零窗口/20|夹爪变化/160|
|---|---|---:|---:|---:|
|semantic|repeat_predicted_current|0.0011304|20|0|
|semantic|repeat_online_current|0.0010204|20|0|
|semantic|reverse_future_time|0.0008498|16|0|
|geometry|repeat_predicted_current|0.0010801|20|0|
|geometry|repeat_online_current|0.0009776|20|0|
|geometry|reverse_future_time|0.0008825|18|0|

未来分支动作loss梯度非零；每token未来与当前梯度同量级，原始梯度及grad×input均在JSON。未来4组的总L2不能直接与当前1组混称每token重要性。原视频仍按S-VAM设定冻结；没有为了做梯度测试引入CUDA双线性插值的不确定性。

融合前原视频贡献远大于语义/几何，残差相对原视频很小，未来预测与当前预测高度重合。新增证据支持“有读取但弱、独特未来信息贡献有限”的解释；BF16量化和小残差也限制了动作变化解释。未证明读取错误已排除到每个环节，也未证明这些非零变化改善控制。正式同结构对照仍不支持可信额外OOD收益。在线教师成本仍计入S-VAM推理。

![S-VAM未来分支](figures/svam_future_branch.png)

## 6. Robust-WAM：区分原始queries、预测头和采样条件

40训练窗口/20episode、20独立验证窗口/10episode。四个相同动作噪声时刻比较：同视频memory、状态和初始epsilon，实际采样动作 vs (1−t)GT+t·epsilon。全部60窗口t=1原始query/头完全相同，手工跟踪最终动作与原生4步Euler逐值一致；未来教师在完成采样之后才提取，不能进入query输入。两条件都eval，避免将dropout或不同t混为输入分布变化。

验证集同噪声时刻结果：

|动作噪声t|实际采样头cos|noisy-GT头cos|query相对L2差|实际头时间shuffle后cos|
|---:|---:|---:|---:|---:|
|1|0.68858|0.68858|0.00000|0.68868|
|0.75|0.69119|0.69117|0.00348|0.69132|
|0.5|0.69438|0.69439|0.00369|0.69458|
|0.25|0.69919|0.69919|0.00489|0.69937|

以t=.5为例，复制当前未来cos=0.91395；原始query跨相机cos=0.97432，减去窗口共同query均值后跨相机cos=0.88352；预测头跨相机cos=0.98196，真实教师=0.32165。原始query不能仅因头输出相似就被宣布全部坍缩。

未来相对当前的变化：预测delta MSE=0.0007959，零变化基线=0.0002241；delta cosine=0.25912。时间shuffle仅在每相机内部进行。各时间/视角和训练/验证结果完整保留，没有只凭绝对cos忽略时序变化。

固定同容量线性probe（264输入、λ=1，训练标准化，未调参；不是部署模块）：

|probe输入|验证未来cos|复制当前cos|delta MSE|零变化MSE|
|---|---:|---:|---:|---:|
|current_only|0.77893|0.91395|0.0005757|0.0002241|
|q_sampler_t050|0.68620|0.91395|0.0008172|0.0002241|
|q_gt_t050|0.68599|0.91395|0.0008177|0.0002241|
|q_sampler_t025|0.69599|0.91395|0.0007917|0.0002241|
|head_sampler_t050|0.73634|0.91395|0.0006866|0.0002241|
|current_plus_q_sampler_t050|0.75547|0.91395|0.0006368|0.0002241|

对已经保存的有限query缓存做CPU时序读出（不新增模型前向）：

|原始query/目标|同相机不同时刻的两两cos|时间标准差/RMS|
|---|---:|---:|
|q_sampler_t050|0.825328|0.360946|
|q_gt_t050|0.825319|0.360959|
|q_sampler_t025|0.733476|0.450159|
|head_sampler_t050|0.984414|0.127739|
|target|0.924850|0.230842|

定位结论：在相同t的eval诊断中，训练式noisy-GT与实际采样的头cos差只有约10⁻⁵量级，且训练样本上的头也弱。因此“主要因为执行时动作输入分布改变”没有得到支持。预测头表现出强跨相机混合和弱目标时间区分，但原始query存在明显时间变化：t=.5时同视角时序cos约0.825，t=.25约0.733，远低于头的0.984，不能宣布所有query坍缩。原始变化也可能来自位置编码或动作噪声，未证明就是有用未来语义；也未证明仅最终头一个环节出错。固定probe未找到query增量收益：current+query=0.75547，current-only=0.77893。但连压缩后的current-only probe都不能达到直接复制当前的0.91395，这暴露了样本/读出容量限制，不能由负probe推导queries绝无未来信息。损失优化、原始query编码和读出容量各占多少仍未知。

实际采样与示范动作差单独记录，不能把“与示范未来不一致”本身当作实现错误，因为动作不同可以导致不同正确未来。probe的正/负结果分别只说明该固定读出能否恢复信息，不代表所有非线性信息，也不等于策略使用了该信息。没有重复已经失败的高学习率试验。

![Robust query/head诊断](figures/robust_query_head.png)

## 7. 修正决定、预算与未完成项

**不启动新训练，结束扩展并写课程报告。** 唯一考虑过的候选是agra_observed_target_only，但本轮未建立一致的未来目标特异性错误或冲突。复制当前强、projector不够好、少量未加权梯度较大，均不足以单独证明删掉未来目标值得作为修复。此处不是预算耗尽或追求显著性而停止。计划与未运行项见[correction_plan.md](correction_plan.md)。

截至最近Slurm记账：本轮实际分配GPU 0.4003小时，软上限10小时；预约上限4.4167小时。实际成本包含C0节点暂存、模型加载、固定动作重放和诊断，非仅模型前向；最终准确数值见evidence/progress.json。旧v3的74.48小时不改写。本轮没有新策略checkpoint，因为没有新策略更新；现有5项诊断严格恢复各自seed0/5000-step checkpoint并校验参数集合、共同初始化身份与SHA。没有下载权重、上传文件或删除旧结果。

未知/未做：真人确认；逐帧接触因果定位；背景attention机制的受控干预；当前与未来监督的因果拆分；三seed机制诊断；S-VAM未来分支闭环消融；Robust更复杂读出能否恢复额外动态；完整LIBERO-Plus或新任务泛化。0个新控制成功率，0个修正模型/恢复验证，不能填成已完成。

本轮所有新输入均来自旧开发或原episode-disjoint训练/验证划分。v3 final 对v4已暴露；它保留历史正式地位，不再可用作新模型未见测试。

结论：AGRA有有限正向控制信号，但未来机制未证实；背景失败是多种行为问题的共同弱项；S-VAM学会生成目标、未来读取弱且重合高，未显示额外控制收益；Robust头的时空读出较弱、原始query有时间差异但其未来目标信息仍未证实。无需再跑更大的训练或同批final来完成本课程项目的可信结论。
