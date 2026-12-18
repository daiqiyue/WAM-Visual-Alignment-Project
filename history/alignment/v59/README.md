# Clean未来末端位置的动作读取对齐：只读GPU资格

[冻结配置](plan.json) · [实际作业](jobs.json) · [动态状态](probe_status.json) · [已完成CPU60例几何审阅](../v58/findings.md)。

假设：Theia逐patch未来变化图比较分散，未必告诉策略该看哪里。可以利用clean示范已有proprio中的末端XYZ，把t+2末端位置投影到T0外部相机，用一patch标准差的归一化Gaussian位置图监督动作实际cross-attention读取。未来XYZ只进loss，不作为动作输入；不是物体分割/接触标签，是否改善控制尚未知。

额外信息明确：相机标定来自官方clean LIBERO的CPU模型构造，并非8D数据自带字段。不用Plus图像/环境参数/物理起点，不生成新的RGB训练画面，不增加视觉教师、不改变action head。原Theia point监督、视频与动作FM保留；最终推理不需要几何标签或教师。

本次只读H100作业7110992已实际RUNNING，通过分配GPU算术/同步及C0 staging。16个clean训练窗口只测实际Q/K/V、原生action/RNG相等、H17/videoLoRA/action-reader梯度以及移除教师后的native4Euler采样，不更新任何参数。20个独立episode-level验证窗口按10任务各2窗固定，既不训练也不拟合系数。16窗校准规则沿用v54：video/action-reader组对native action+video梯度比例0.1的系数中位数取较小者；这一定义不包含point项，明确保留原规则。

坐标已由全部60个固定训练例的叠加图和原生图像翻转源码核查：相对OpenCV相机投影helper使用flip_x。256→224全图缩放后映射14×14 patch，未来动作offset2对应state前缀后的query3，保留T0 external196格的原time/row/view/col排列，无新增token或位置偏移。

任何后续训练都须先通过本检查和真实恢复/小样本资格，并新增相同几何可见性/future mask与同系数uniform对照，独立C0；旧v56若mask不同只能作背景参考。当前不自动准入训练或评测，不因OOD选teacher/层/权重。

只新增5MB资产预留，整个Shared上限400GB；包含全部固定在途条件预测390.197GB不是实测峰值。保留全部旧checkpoint/失败记录。当前几何方法策略更新0、rollout0，无控制收益结论。
