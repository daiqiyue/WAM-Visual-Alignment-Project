# 原生动作注意力只读探针：真实GPU已完成

GPU7106323 COMPLETED0:0，分配540秒（0.150GPU小时），H100。没有构造optimizer，没有策略更新、没有新rollout；全部trainable参数指纹前后相同。

16个固定clean训练窗口上，观察真实Q/K/V后动作FM与原前向逐元素相等，Python/NumPy/Torch/CUDA RNG相同。实际SDPA context与FP32重算最大相对RMS 0.007935，低于预锁0.02容差；这是BF16算术下的近似核对，不声称attention概率逐位一致。独立缓存时间/相机核对最大误差3.73e-09。

| 明确的接口 | 实际值 |
|---|---|
| 动作原始时间索引 | 0–7，未移动PE |
| 状态token前缀 | 1 |
| 物理动作offset2对应query | 3 |
| memory布局 | 2time ×14row ×2view ×14col =784 |
| 读取的当前外部视角格 | 按time,row,view,col选196位置，并非直接前196 |
| 最后cross route7 | native block14；H17 base + H27残差reader |
| 目标 | clean Theia(+2)−Theia(0)的768维patch norm归一化位置图 |

目标只在真实动作前向之后进入KL；原始video memory/未来噪声token/动作归一化均保留。目标梯度实际到达H17、video LoRA和action/readers。各头的full softmax概率先平均，再在当前外部196格内条件化；不强制总外部相机质量，但可能间接改变跨头分配。

只用16训练窗口校准得到固定系数 **0.00032764076018989034**；没有用heldout或OOD拟合。固定系数对应加权辅助梯度/原action+video梯度的中位数：video 0.0223，action/readers 0.1007。不是每个窗口都严格10%。20个heldout窗口只读，未优化，不能据其KL声称表示已学会。

移除所有capture hooks、runtime教师对象和loss-only projector后，原生4Euler/8×7采样重复精确，routing0..7重复4次。教师编码成本详见probe_completed.json，包含本探针的训练窗口与验证读出，不代表独立策略训练成本。

这证明新loss有正确的实际策略梯度路径，不证明闭环收益。仅准入v55三个条件的16/512资格；长训练与新闭环仍未准入。v53位置图会响应机械臂、桌面和相机变化，不能当作GT物体或动作因果标签。

[完整真实测量](probe_completed.json) · [冻结源与规则](plan.json) · [有限资格](../v55/README.md)。
