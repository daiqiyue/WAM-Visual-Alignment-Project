# v28 当前状态 · 已退出研究主线

2026-11-11 按用户要求撤下针对评测扰动设计的训练路线。本版本相关策略权重已删除。v14 的光度增强对照权重作为历史参考保留。v28 和 v31 原为只读诊断，无新增策略权重。历史结果、日志、录像和冻结源码快照保留用于审计。

[清理范围与实际执行记录](/path/to/Conv_AI/alignment/cleanup_20261111/README.md) · [当前视觉编码器对齐入口](/path/to/Conv_AI/alignment/VISUAL_ENCODER_ALIGNMENT.md)

以下保留旧状态快照。

---

UTC 2026-11-11T08:25:13.322050+00:00：v28独立CPU诊断已完成24条已有命令回放，1,563参考状态逐步精确，24初态/终点一致，3张目标时间图实际AI查看，0新GPU/训练/策略评测。三个背景失败并非同一阶段：任务7/9未建立目标物双指接触，任务6有杯子放置与巧克力目标分歧；不是已证明的感知或未来表示因果。缺库失败168CPU秒及修订保留；总790CPU秒。下一步仅实现原4步采样动作一致性的资格原型，教师/头/层/LR不变，未提交新训练，目标active未达。入口：[完成报告](/path/to/Conv_AI/alignment/v28/completed_findings.md)。以下保留历史快照。

UTC 2026-11-11T08:09:53.954109+00:00：v28首次CPU6953102因CPU缺少MagickWand搜索路径，在0物理步时失败（168CPU秒、0GPU）；失败源码/计划/日志保留。独立revision1复用既有库路径，资格6953193/终审6953194已提交未完成，24案例/指标/严格状态要求不变，0新策略采样。入口：[当前状态](/path/to/Conv_AI/alignment/v28/current_state.json)、[修订说明](/path/to/Conv_AI/alignment/v28/revision1/README.md)。以下保留历史快照。

# v28：已有动作的任务阶段诊断

当前为CPU资格运行中，主24回放尚未运行，不是新alignment训练。入口为current_state.json与evidence/plan.json。

上一轮v27真实完成两个5000训练、80新增开发rollout与两组142验证：Full Aug9/10 clean、20/30 OOD；Full Memory10/10、19/30，弱于旧Aug24/30和旧Memory23/30。全部保留，不扩展该组合。首块动作更不敏感仍未改善闭环，所以本轮从现有命令提取后续任务阶段。

四锁定策略×任务6/7/9×clean及已暴露背景案例，共24条原执行序列，不加载策略、教师或GPU，不重新映射已转换夹爪。先资格3条：旧Memory背景6/9（各521历史状态需逐步精确）和clean6（初态/本体感觉/终点精确）。资格复用，主阶段只补其余21条。原BDDL逐项目标是成功标准；双指接触、EEF到body原点距离及抬升仅是诊断proxy。

无camera observation、offscreen/window context；CUDA_VISIBLE_DEVICES为空。指标采集必须保持缓存物理状态及RNG。历史中间状态缺失的轨迹不声称逐步等于旧轨迹，仅核对可用初态/终点。CPU回放不充当新独立策略评测，不改正式表，不用140预留。

所有产物、日志位于授权team共享目录，代码与个人报告位于personal scratch。资源以当前Slurm/硬配额为准，无GPU小时软上限。
