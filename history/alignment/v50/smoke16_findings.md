# Dense DINOv3教师：两组16步实际正确性结果

控制GPU7101701完成643秒、独立CPU7101704完成17秒；DINO GPU7101707完成516秒、独立CPU7101709完成20秒。GPU分配合计0.321944小时；预检CPU7101679完成259秒。

两组均独立从同一C0开始；所有340个训练张量、optimizer/RNG/下一更新和原生四步八层动作采样精确恢复通过。Theia RAM-only目标与原BF16 clean缓存逐图一致，首16步sample/动作loss/对齐loss/视频loss/梯度范数均逐位复现旧控制。没有改变动作头、H17、学习率、0.1 loss权重、归一化或位置协议。

第一步动作H17梯度范数8.17494e−5；加权对齐H17梯度分别约1.07896e−6/1.08257e−6，对videoLoRA参数的对齐梯度分别1.12940e−4/1.30624e−4。它们证明梯度通路存在，不代表对齐已足够、动作有净帮助或OOD提高。

教师targets及模型forward在执行测试中被禁止调用，原8×7动作采样仍有限且重复一致。Teacher targets只使用clean train/validation；最大64项CPU RAM缓存，没有持久化特征文件。教师成本计数记录到checkpoint保存时，不含之后恢复探针；GPU分配时间涵盖全部，不混称纯训练计算时间。

资格验证只用固定20窗/10episodes，不称主实验的71episode全验证。当前/未来/相机读出、重复当前教师和固定下一任务错误标签全部保存；不能把不同教师cosine loss直接排名为教师质量。

DINO512的GPU7102121、CPU7102127已按两组16步核验依赖提交，独立重新从C0开始，只拟合固定四训练窗。尚未完成512，也没有新rollout或主训练准入。

[全部真实点、梯度、成本与checkpoint](smoke16_completed.json) · [控制独立核验](control_smoke16_verified.json) · [DINO独立核验](dinov3_smoke16_verified.json)
