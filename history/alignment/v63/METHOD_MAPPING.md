# 映射与限制

冻结CLIP-L14/CSA核心仅用于训练空间标签，原native多层动作读取、Theia点监督、action/video FM保留。教师只读clean当前RGB与原instruction；无未来/Plus输入。当前只读梯度测试；加batch轴不改损失数值、系数或采样/RNG。SCLIP为核心算子端口，非完整原论文复现；热图/梯度不代表控制收益。
