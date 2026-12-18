# 两组16步及DINO512全部独立核验完成；扩大实验在v51分开执行

512GPU1509秒/CPU48秒，曲线CPU174秒完成且实际AI查看。有限目标学习，不是控制收益；独立动作验证退化保留。v51已提交CPU/部署/条件训练链，主训练尚未实际开始。

[512全部结果](smallfit512_findings.md) · [新独立分支](../v51/README.md)。

---

# 最新：两组16步核验完成，独立C0 DINO512已RUNNING

GPU7102121实际运行，CPU7102127待其成功。主训练尚未准入，无新增rollout。16步的全部真实证据见[smoke16_findings.md](smoke16_findings.md)。

---

# 最新：两组16步完整核验通过，DINO512已提交

控制与DINO分别GPU643/516秒、独立CPU17/20秒；340张量/optimizer/RNG/原生采样和无教师执行通过。控制缓存替换首16步逐位复现，videoLoRA对齐梯度实际非零。资格不是控制收益，验证只有20窗/10episodes。DINO512 GPU7102121、CPU7102127在两组16步核验后独立C0运行；当前512未完成，主训练未准入，无新rollout。[实际结果](smoke16_findings.md)。

---

# 单一教师替换：独立C0小样本检查

CPU预检7101679、两组16步GPU7101701/7101707及其独立CPU7101704/7101709已提交。当前只表示提交，不能算训练或正确性完成。DINO512尚未提交，main20k未准入，无新增rollout。

保留warm-native动作DiT、H17、video/action LoRA、0.1 cosine、动作/视频FM、学习率和采样协议。唯一方法因素为普通Theia到既有DINOv3 dense patch教师及其必要预处理；与正在运行的full-scratch50k头实验分开。

教师标签只由clean LIBERO训练/独立验证图像按需计算，最多64项CPU内存缓存，不创建磁盘目标文件；避免额外十余GB缓存。两组均从C0独立开始，不继承16步为512起点。控制先核对原Theia BF16标签和首16步逐位一致，DINO检查真实动作读取的视频LoRA对齐梯度、恢复和禁止教师执行路径。

v49诊断的光照/传感器信号有好有坏，背景没有一致改善，不当作控制收益。只有实际正确性、拟合和独立验证读出检查后，才另作main准入决定。

[固定方案](plan.json) · [资格决定](qualification_admission.json) · [真实作业](jobs.json)
