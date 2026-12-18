最新：两个40图CPU检查均完成并全图AI查看。直接patch→文字读出仍缺少可靠任务物体空间目标支持，未准入策略。

[Theia结果](findings.md) · [真实CLIP对照](actual_clip_control_v1/findings.md) · [CSA单因素后继](../v62/plan.json)

# 任务文字相关性：clean训练图的只读教师检查

本候选检查能否用现有Theia的CLIP输出层构造任务相关的空间监督。它不是已完成的策略方法；目前策略更新和新增rollout都是0，主训练未准入。

原动机是：此前几种对齐的目标能拟合，却没有稳定控制收益。这里先检查教师能否在当前clean画面里区分任务指令及空间位置；不把旧开发环境、OOD图像、扰动算子或相机标定加入标签。

固定10个clean训练episodes/10任务，每episode约25%与75%两个窗口、双相机，共40张相关图像；不是40个独立示范。按任务内episode哈希和预先规定的缓存阶段覆盖选择，未查看目标得分、视觉可见性或策略成败。所有案例和两种预定读出一起保存。

现有Theia encoder BF16缓存 → 已发布且冻结的CLIP translator（14×14×768 → 16×16×1024）→ 按官方源码还原特征尺度 → 冻结CLIP视觉post-LN/投影 → 与10条原任务文字的冻结CLIP text embedding计算cosine。对patch使用图像级post-LN/投影是本候选的探索性接口，不是官方定位保证；没有真实物体mask，不能报告定位准确率。

两个固定读出是当前任务cosine，以及当前任务减其余9任务均值。统一area映射至14×14后，softmax温度固定0.05。保留rank、原始数值范围、相对uniform的TV/熵/top20质量；图用统一0至3/196颜色范围，不按每张图最小/最大值拉伸。

新增CLIP权重只有一种safetensors格式，按固定公开revision与LFS SHA校验，避免同时下载bin格式；Theia权重和图像特征复用。只实例化CLIP文字塔与小输出层，不运行CLIP图像编码器；没有新图像编码、训练目标缓存写入、GPU计算或环境渲染。当前CPU FP32读旧BF16特征，不声称与将来GPU BF16数值相同。

只训练clean数据的限制仍适用。发布Cosmos/策略C0见过libero_all；预训练视觉/文字基础模型使用各自发布先验，不声称从零仅用LIBERO预训练。

[固定40图与来源](diagnostic_plan.json) · [实际作业](jobs.json) · [下载校验](asset_fetch_completed.json) · [状态](STATUS.md)
