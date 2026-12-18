# 两组16步及DINO512全部独立核验完成；扩大实验在v51分开执行

512GPU1509秒/CPU48秒，曲线CPU174秒完成且实际AI查看。有限目标学习，不是控制收益；独立动作验证退化保留。v51已提交CPU/部署/条件训练链，主训练尚未实际开始。

[512全部结果](smallfit512_findings.md) · [新独立分支](../v51/README.md)。

---

# 当前实现与实验界限

| 项目 | 实现 |
|---|---|
| 策略初始化 | 独立原C0，原生动作DiT LoRA及既有多层残差读出；与full-random头实验分开 |
| 表示监督 | H17 post-block特征经原2048→768 projector，对齐冻结教师patch；H17也实际进入动作memory |
| 教师替换 | 既有DINOv3-B16，移除CLS及4register，14×14 patch768；不是Robust-WAM的CLS query训练 |
| 时间/相机 | 当前RGB0及未来+2，两相机独立；+2只是压缩未来[2,4,6,8]组的代表，不称完整动态监督 |
| 空间 | 同一全帧224范围、原生14×14；沿用已有Cosmos拼接顺序，不重排动作位置 |
| 优化 | 原动作FM、视频FM和0.1 patch cosine；原rank8 LoRA、1e−5学习率、batch1/accum1 |
| 教师精度 | FP32冻结权重、BF16 autocast、CPU BF16舍入；Theia处理器与DINOv3 ImageNet预处理分别固定 |
| 存储 | 教师只用64项CPU RAM LRU，不落盘；训练NN成本单独计量。控制只读旧clean缓存作功能一致性检查 |
| 执行 | 教师不构建或禁止调用；projector只用于loss/readout，可能为checkpoint契约保留载入，但不执行于动作路径 |
| 正确性 | 16步控制精确前缀、真实videoLoRA对齐梯度、完整参数/optimizer/RNG恢复及原生四步采样 |
| 小样本 | 两组16步独立C0；DINO512再次独立C0，只用固定四训练窗；资格验证固定20窗/10episodes，不混称71episode主验证 |
| 读出 | 当前/未来、两视角、重复当前教师及固定下一任务错误标签；均不作为query或策略输入 |

这是AGRA式监督的一个教师对照，不称原论文完整复现。教师与其预处理差异同时记录，不把计算/架构差异说成单一loss因果效果。v49已暴露OOD图像和特征仅作诊断，绝不进入本阶段训练加载器。发布C0见过libero_all；本轮后训练只用clean LIBERO-10。
