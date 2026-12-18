完整140开发评测已完成：clean20/20；light34/40、background13/40、sensor19/40，OOD66/120。相比无对齐68/120净−2、普通Theia62/120净+4，未证明整体收益，不追加此分支步数。[全部真实结果](completed_evaluation_findings.md)。

---

最新20k不改变方法：只从clean外部相机RGB时间差产生loss空间权重，腕部均匀；推理移除教师/projector，不运行RGB权重计算，原生动作头与8路残差reader保留。验证结果和闭环进度见STATUS。

---

# 15k核验与匹配验证完成；固定20k训练正在运行

GPU7092964/CPU7092965完成8115/19秒，308episodes、13749不同窗口；独立CPU7102521完成全部142窗和71episode配对。动作FM相对普通Theia−0.1378%，34episode较低/37较高；统一教师loss+3.8466%，不当作控制收益。GPU7092966继续20k，140条开发评测尚未运行。

[15k真实结果及证据限制](review15000_v1/findings.md)。旧结果与冻结源码不变。

---

# 最新：运动加权10k完成并核验，15k已运行

GPU7092962 COMPLETED0:0/7474秒，CPU7092963 COMPLETED0:0/113秒，308训练episodes/9452不同窗口。相同142验证窗动作FM：无对齐0.004303638、普通Theia0.004328147、motion0.004312025；motion比普通Theia低0.3725%，45/71验证episodes较低、26较高；共同均匀教师读出loss反而高4.147%。这不是OOD收益，尚无新闭环结果。

全部340张量、optimizer/RNG/下一更新、原生采样及标签/权重不进入推理的检查通过。独立CPU统计的编号类型错误已修正，原7099236失败记录保留；7099265完成，仅CPU重新统计。固定20k/140开发评测不变，GPU7092964实际15k续训运行。CPU7099381整理所有30,000个已提交训练点和真实验证曲线，尚未声称实际查看图表。

[10k匹配统计](review10000_v2/findings.md) · [独立完成证据](main_endpoint_10000_verified.json)。

---

5k实测：motion vs均匀Theia同142窗动作FM低0.0716%，共同uniform教师读出loss高4.843%，无OOD结果。只改external损失空间权重，腕部均匀、RGB不变；weightedloss不与uniformloss直接排名。原20k/140开发继续。

全数据主训练协议已锁定但未准入：独立C0、308/71episodes、142窗验证、20k固定endpoint，保持warmC0/LoRA/八层读取/H17/Theia0.1。比较已有同预算均匀Theia与无对齐控制，不混用随机全head/P结构。只改外部loss空间权重；main/qual权重不串接。[固定协议](main_protocol.md)。

已执行：RGB帧差仅用于loss权重，不改变RGB或actor memory。外部权重mean1/min0.5，腕部全1，当前/压缩未来位置使用同一外部map。两组16更新实际H17梯度非零，zero分支复现旧Theia前缀。保留半均匀监督，静止目标仍可能欠强调；不是GT mask。

New proposal: loss-only clean RGB temporal saliency weighting of existing frozen Theia absolute patch supervision. External camera only; wrist uniform. No additional representation, teacher, loss-regression target or action input. Not yet trained or shown effective.
