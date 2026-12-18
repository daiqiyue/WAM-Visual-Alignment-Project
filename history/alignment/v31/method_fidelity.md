# v31 方法契约

v31是当前项目采样动作一致性目标的只读诊断，不是新增训练模型，不冒称原S-VAM／Robust-WAM／AGRA完整复现。复用v30原生动作接口，含原有future tokens、8层memory、两相机与原归一化、BF16时间、位置和四步采样，未重新设计动作头。

C0发布预训练见过libero_all；v30后训练仅LIBERO-10。两个端点是相同C0和已锁定v30 seed0／5000步，20窗口完全复用旧训练机制样本，20个不同episode在两端点重复测量，不是40个独立示范，也不是验证集。背景与光学分支取的是各自原固定窗口，不能把跨分支差别单独归因于扰动类别。

实际辅助目标为同初始噪声的clean与perturbed四步采样preclip归一化动作，clean目标detach。只在辅助学生前向关闭64个action LoRA参数梯度，保留输入memory到video/readers的梯度；主动作FM仍训练这些action LoRA。原未来RGB仅进入视频FM损失，动作标签仅进入动作FM监督，不进入教师采样。无新视觉教师或在线模块。

梯度统计分别比较半clean／半aug动作FM和加可用视频FM的参照，五参数组全部报告。λ在求梯度之前相乘，保留实际BF16图；CPU FP64只用于标量归约，不改变模型精度。分别求梯度后相加不等于完整BF16 backward、clip或AdamW的精确更新，不是控制因果。零向量cosine不可用，不报告为零相关。

每个端点检查336张量数值、所有参数身份／版本／requires_grad、模式、hooks、RNG、缓存和trace均恢复，梯度缓冲不积累。未创建优化器、未进行策略rollout、未保存新训练checkpoint；正式3278和140预留不动。
