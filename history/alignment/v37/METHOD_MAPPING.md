# 当前路线对应关系

本轮正在训练无视觉对齐的基线，目的在于检查原v6随机action head是否仍欠拟合；不是新增的AGRA、S-VAM或Robust-WAM结果。

视频仍是发布的Cosmos-Predict2.5-2B/DiT4DiT C0，发布模型见过libero_all；后训练只用clean LIBERO-10。原v6动作头与桥接模块从随机初始化开始，共167,287,560个可训练参数。本轮精确恢复它已经保存的5000步参数、AdamW状态和RNG，原head学习率1e-4、视频LoRA学习率1e-5，原动作/视频FM目标不变。

动作八个cross-attention层依次读取视频post-block隐藏层 `[0,4,8,12,15,19,23,27]`。每层保留原784个视频tokens，由共享的LN、2048→256、四个空间Transformer blocks、256→2048桥接模块处理。输入包含两相机当前观察和未来噪声位置，沿用原时间/视角排列；不能把它称为没有future tokens。真实未来RGB只进入原视频训练目标，真实未来动作只作动作loss标签。

当前没有视觉教师或对齐loss。原v6代码中AGRA/S-VAM的多层接口兼容性，不代表这轮已经完成它们的训练。后续若扩展，它们仍需独立初始化、匹配预算和冻结范围的对照；不会把当前基线续训结果直接算作某个alignment方法。

16更新资格、下一步完整参数/优化器/RNG恢复、原生四步采样，以及新评测Policy/IPC逐位物理动作一致性均已实际通过。部署检查使用旧5000文件，0次训练、0条新rollout；20k端点还需本次训练和独立CPU核验真正完成。

20k后的40案例在结果出现前固定，沿用全部10任务×clean/光照/背景/传感器类别、init7，不按成败筛选。旧20k warm策略的40条对应结果只作为复用参考：它保留发布动作初始化，并使用不同桥接和更新范围。二者的差异不能解释为alignment效果。旧随机头5000的0/4是init0的不同案例，也不声称与新40案例构成配对训练时长实验。

[固定案例和来源](closedloop_protocol.json) · [可读案例表](closedloop_cases.csv) · [恢复与部署实测](deployment_probe_result.json) · [实际学习进展](learning_progress.md) · [后续执行合同](continuation_plan.json)
