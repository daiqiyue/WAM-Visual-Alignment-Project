# 当前KV续训：最终5000更新、全部固定验证点已完成

[完整真实学习曲线及原始CSV](learning_review/CPU_7262994/learning_progress.md) · [同预算逐窗口/episode/任务比较](matched_validation_15000/findings.md) · [真实GPU成本](learning_review/CPU_7262994/training_costs.json)。

主GPU7262336与独立CPU7262337均COMPLETED0:0。额外CPU7266973直接检查最终序列化文件，参数/AdamW/RNG全状态SHA和GPU保存时一致，336组optimizer moments为有限FP32，所有计数为15000。GPU端物理动作恢复、跨节点下一更新逐值重放也已完成。详见[最终状态证明](final_state_verified.json)。

固定验证五点10000/10016/11000/12500/15000齐全。10k→15k辅助KL下降约0.131%；相对同预算对照下降0.093%。动作FM相对对照仅低0.0132%，MAE低0.0505%，first-four MAE高0.2178%。辅助20/20窗口均微幅改善；动作FM的71个episode中36改善/35退化。保留全部原始点和各方向差异，不能将其当作控制收益、独立重复或充分收敛证据。

动作验证142窗口/71episodes；辅助20窗口/10episodes（十任务各两窗）。共同起点为v18410k+完整AdamW，“无新增KV损失”不是未经后训练的发布模型。训练实际308episodes/4880不同RGB窗口，和父段重复，不称扩数据。

本轮训练前后排错、资格、只读对照补测及主训练合计2.57917 H100 GPU小时；主训练两次分配合计2.10306小时。均为实际分配，含验证和保存；不包含旧复用对照训练与将来的闭环评测，也不是全项目预算上限。

固定140开发调度7260528已运行，首片GPU7266991已提交但仍排队。新成功率为空；最终固定15k，不用新Plus结果选checkpoint，不自动继续加步数。全部科学配置与52份冻结来源未改。[实时执行入口](execution_progress.md)。

旧首版aux误标签分析的原文件和[erratum](learning_review/CPU_7262993/analysis_erratum.json)保留，终点图使用已修正标签。
