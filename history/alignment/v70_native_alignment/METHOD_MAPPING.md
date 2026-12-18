# 实际验证补充

已拟合的LN/linear只用于监督读出，未替换actor输入。512训练窗/142独立验证窗已测，真实future标签只在loss；动作loss与future loss都能到达同一实际memory，future loss能到video LoRA，但未执行策略优化器更新。确定性采样修复是等价数学实现，不是方法贡献。读出未来变化尚未优于零变化基线。

---

当前仅field projector原语：native B,T2,row14,camera2,col14,D → 按teacher确定性crop ROI采样8×8 → loss-only LN/linear。原生actor仍保留784token，不读取projector输出。T0=当前，T1原生latent对应future[2,4,6,8]。CPU几何和梯度通过不等于教师目标已学会，更不等于闭环/OOD收益；尚未做策略训练。
