# 最新核实（UTC 2026-11-18T06:05:33.649513+00:00）

20k完整主训练及独立CPU恢复均已完成；不是仍停留5k。锁定step_20000_locked.pt SHA448653d53d0a10b192ef190ee86ee9b1e5e88b9abf3b091c2f9e6daf07b40d34。实际覆盖308训练episodes/17788不同窗口。复用该模型的140固定开发评测在独立[v71目录](../v71_csa_evaluation/STATUS.md)执行，本轮未重新训练。以下保留历史快照。

---

# 单seed全数据主训练：任务相关空间注意力对齐

前置资格已真实完成：v63 GPU/CPU的40标签/16梯度/20读出/原生无教师推理，以及v64 GPU7115020/CPU7115021的16次真实更新、全部340张量/optimizer/RNG/下一更新恢复。资格权重不会继承到主训练。新方法尚无闭环成绩。

主训练独立从相同发布C0重新开始，只使用clean LIBERO10全部308训练episodes；71独立验证episodes/142固定窗口，20k预计17788不同窗口。C0发布前见过libero_all。

唯一主比较变量是实际动作cross-attention的位置目标：v56 uniform换成冻结CLIP-L14 + CSA核心的当前外部相机/任务指令空间分布。固定原uniform系数0.00032764076018989034、原Theia motion/future-valid eligibility、原动作/视频FM与.1 Theia点监督。原warm动作DiT、8路reader、video LoRA和340 trainable张量保留；无新动作输入/相机标定/数据增强/Plus训练数据。

教师仅进入loss，推理移除Theia、CSA与loss projector。CSA是官方核心末层算子的适配，未声称完整SCLIP论文复现。CPU40图全部保留，部分书本/腕部案例仍不可靠；热图与梯度不是控制收益。

固定预算20k，5k/10k/15k/20k保存并各独立CPU核验；不自动超过20k、不因开发成绩更换checkpoint。主5k首16条必须精确复现16资格（仅用于验证执行一致），但从C0起步。后续主段只续自己上个锁定段，全状态/RNG验证。

主比较为同20k的v56 uniform（相同架构/初始化/学习率/eligibility/point/action/video目标）。无对齐和普通Theia是历史上下文参考；不同接口/对齐层差异不归因一个loss。锁定沿用v45的140个已暴露开发案例，20clean+120光照/背景/传感器OOD。不是完整LIBERO-Plus，也不是未见final，不重跑v3正式表。案例与模型终点在成绩前固定；没有按成功率筛选或重试有效失败。

CPU完整数据准入7115221和接续7115239均已完成。四段GPU训练及CPU核验已提交，5k GPU7115241实际RUNNING，其余依赖中。检查jobs.json、submission_status.json和各endpoint_verified.json。完整20k后仍需核对部署/真实评测；当前140闭环未运行。

Shared为整个课程目录上限400,000,000,000B。候选2GB预留含16资格/四主段/140录像/atomic峰值；所有固定在途条件总预测395,662,328,983B，非实测峰值保证，保存前继续全目录扫描。快照只复制小代码/记录，Shared二进制资产用精确SHA绑定的链接，不复制到personal。

[冻结科学方案及140案例](execution_plan.json) · [作业](jobs.json) · [CPU准入](preflight.py) · [独立16真实恢复证明](../v64/qualification_verified.json) · [空间预留](../resource_reservation_20261116_CSA.json) · [调度接续](launch_execution_plan.json)
