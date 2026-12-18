# 机制和限制

v59是在Theia point对齐上追加训练-only运动学位置目标的探索，并非原AGRA/S-VAM/Robust-WAM复现，也不能说只换了视觉教师。未来示范proprioXYZ是监督标签，额外clean相机标定是有意使用的元数据；没有真实物体mask/深度真值。

`target.py`只读data.episode中的t+2XYZ，当前proprio逐元素核对，投影/flip/patchGaussian后detach。actor forward只取原current observation和seed；对标签构造核对RNG未变。native block14/crossroute7实际memory(H17base+H27residual)、query3和external196位置捕获复用已完成v54接口。`probe.py`没有optimizer，只校准clean16窗口梯度，验证均不拟合；推理移除capture、teacher和projector后必须重复动作逐元素相同。

60个投影图一致性是AI可用性审阅，没有人工像素真值，不是几何精度或鲁棒性成绩。关注未来夹爪不保证关注任务物体，输入分布泛化收益仍须匹配闭环检验。uniform对照必须共享同mask/系数，避免把eligibility变化当成位置目标效果。
