4k资格更新：同一H17教师/原动作头/八层残差读取、λ/LR/precision均不变。额外变化量监督仍未优于零变化；有真实共享video梯度/权重差异，但无新闭环结果。主20k不准入，原失败保留。[真实曲线与决定](qualification4096_findings.md)。

训练执行更新：512的未来差分目标尚未优于零变化，未通过主训练资格。按冻结的训练/验证进展规则只续资格至2048，原loss/教师/层/动作头/LR不改，不继承拟合权重进入主训练。详细原始点与不利action验证结果见[实测](qualification512_findings.md)。

# 变化量监督与对照范围

本项目候选：在已有 warm Theia H17 patch 对齐上增加同相机、同网格的未来减当前特征监督。没有声称文献首创或完整复现。损失目标是真实 clean RGB 教师，不是 S-VAM 的自生成目标。

同一 C0、动作 LoRA/readers、视频 LoRA、教师、H17、数据顺序、AdamW 与 20k 预算；主要匹配对照是原 warm Theia patch，无对齐 warm baseline 为另一个参考。八层 action memory 的基础项均来自实际 H17；delta loss 的视频 LoRA 梯度及部署参数差异必须实测，独立 projector 能拟合不够。

时间监督仅 RGB 0/+2，未来 latent 包含多个压缩 RGB 时刻，限制保留。RMS 归一化只用于损失，不加推理归一化、gate 或残差放大。当前观察和 future 噪声 slots 以及动作重规划不变。GT future 只进入损失。Plus 图像、特征、扰动算子均不进入训练。

与 v37/v38 完整随机 head、v39 强制 P 通道并非同架构因果比较。所有新闭环都是已暴露开发子集，不能当 v3 final 的未见复测。
