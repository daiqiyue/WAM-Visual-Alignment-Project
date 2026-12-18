# 自动评测接续已启动

接续器evaluation_driver.json当前仅等待三组完整20k独立核验；合同evaluation_driver_contract.json已绑定现有科学源代码、固定140案例及已通过的H100执行脚本。之后才做20k各模型部署、最多6个本项目rollout作业并行、全部420完成后汇总。真实失败不自动重试。当前0计分rollout、无新成功率。

---

# 原生接口新三组的评测执行入口

先看[实际发现与已运行范围](findings.md)和[状态](STATUS.md)。当前只完成16步模型的真实部署/IPC/渲染检查，20k计分评测尚未运行。

训练结果在alignment/v72_native_anchor。固定案例每模型140、三模型420，仅旧开发集。必须先完成三组20k的独立CPU准入，再生成evaluation_plan.json的真实checkpoint哈希。

执行顺序：prepare --phase evaluation20k；用resource_h100_v2/deploy20k.sbatch分别对none/current/future做20k部署；三组部署真实通过后，用resource_h100_v2/evaluate20k.sbatch对每组shard0–6运行；全部完成后analyze。命令模块前缀v73_native_evaluation，PYTHONPATH沿用现有工程。

请使用resource_h100_v2中的执行脚本；根目录旧H200脚本保留为冻结源码，不是推荐资源。H100/8462Y+恢复了原精确物理起点检查，不放松容差。真实520步失败不重跑，基础设施失败单独记录，resume必须严格同契约且保留全部失败记录。
