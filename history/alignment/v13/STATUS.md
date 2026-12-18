v13已完成：1000步独立C0训练、60新增有效开发rollout及120唯一记录四模型配对终审通过。clean/OOD：无对齐9/10、9/20；memory一致性8/10、10/20；原动作读取一致性10/10、11/20；校准9/10、10/20。校准相对无对齐OOD净+5pp，描述性区间[-10,+20]pp，无可信大幅收益，目标未达。主增量5488GPU秒，用户GPU小时上限已取消。完整报告alignment/v13/completed_findings.md；旧正式数据未重跑或覆盖。背景新路线已完成379示范CPU身份/时间核对，仍需新原生环境契约；未训练。以下保留历史快照。

v13最新实际状态（2026-11-08）：独立C0的1000步训练6886968 COMPLETED/2116GPU秒，完整参数/全部loss恢复与原生重复采样通过，CPU6886969完成36秒。固定候选30例6887480已RUNNING，CPU6887481及四模型联合CPU6887487等待依赖。已有AugOnly1000参考6887073 COMPLETED/1403GPU秒，30有效：clean9/10、OOD9/20（光照5/7、背景2/6、传感器2/7）；这是单seed暴露开发子集，不是正式测试。候选尚无完整成绩，不能报告收益。真实loss图见alignment/v13/monitoring/training_completed.json。背景原始状态CPU6887549已完成56秒：41示范/10898状态帧，33训练8验证全部通过固定时间检查，原LeRobot RGB/proprio对应仍未验证，尚未用于训练。用户GPU小时上限已取消，遵守实际Slurm权限。以下保留历史快照。

v13校准训练6886968继续RUNNING，最新实际快照911更新，固定500步验证cleanFM=0.00282537、augFM=0.05155690、readout相对MSE=1.10765951；不是闭环收益。AugOnly1000参考6887073已RUNNING。四模型联合分析已固定，并由CPU6887167在候选评测实际提交后安排两终审依赖；目标120唯一行=60新+60旧复用。独立背景数据诊断6887283/6887379完成43GPU秒，12张原生配对图像验证通过，尚未用于训练；原LeRobot对应仍未验证。用户GPU小时上限已取消。

v13独立C0训练6886968已实际更新，当前快照74步；前16步所有loss、梯度范数、样本与增强记录与真实smoke逐值相同。CPU核验通过后，6886982自动提交固定30例校准模型评测。另复用已有AugOnly1000 checkpoint，经CPU6887065/4秒有限权重/优化器、308episode/999窗口核验后，已提交独立30例无对齐参考6887073、CPU汇总6887074；不重训基线。两轮新增评测若全部完成为60条，另复用旧60条，联合120行，不能误算180新rollout。用户已取消GPU小时预算，尚无新完整控制成绩。

v13校准smoke6886738已COMPLETED/527GPU秒，CPU6886739完成17秒；首步H17梯度比0.001993803校准准确，336参数/优化器有限、全部loss/参数精确恢复及native重复采样通过。独立C0的1000步训练6886968已提交（初查PENDING），CPU6886969终审；成功后由CPU6886982自动提交原定30条开发评测。不要与自动协调器重复提交evaluation。用户已取消GPU小时预算限制，实际Slurm资源仍约束；尚无新1000步/闭环成绩。

v13 H100 smoke6886738已实际更新并测得首步校准梯度比0.001993803，正好匹配预定H17目标；初始action/aug/aux验证与原readout一致。仍等待完整16步、精确恢复、native推理与CPU6886739准入，不能算完整训练或新成功率。用户GPU小时上限已取消，后续仅遵守实际Slurm/资源限制，不再询问旧预算。证据alignment/v13/evidence/actual_smoke_prefix.json。以下为历史快照。

用户已明确取消GPU小时预算限制：后续遵守PACE ICE实际账户/QOS/分区/文件系统权限，不再因旧5h/2h数字停下或重复询问预算。v13源码141份与原实验协议保持冻结，已提交H10016步smoke6886738及依赖CPU核验6886739，初查PENDING，不能算训练完成。原7200秒仅保留为本次现有作业的操作性计划窗口，必要时可据实测修订并保留原协议与费用；旧17944秒继续记账。入口alignment/v13/evidence/resource_policy_update.json。以下均为历史快照。

目标已由用户恢复为active。恢复后的首次资源审计：源码141份与CPU准备均有效，当前Slurm队列为空，v13 smoke/full1000/30评测均未运行。原cohort已用17944/18000GPU秒，新增最多7200秒答复仍待定；本次恢复不冒充预算授权。重新开始blocked审计计数1，不沿用旧3次计数、不在首次恢复轮标blocked。下一命令与审计见alignment/v13/orchestration/evidence/resumed_budget_audit_01.json。以下为历史快照。

当前目标等待新增GPU预算确认：连续三次goal轮次中，同一资源依赖仍未解除；本次实查无授权文件、无新增GPU句柄、Slurm队列为空。v13 CPU必要准备已完成（141源、60旧记录/30配对及六类错误拒绝），后续真实训练/评测无法由重复CPU检查替代。原cohort实际17944秒，保守17950，锁定上限18000；请求新增最多7200秒仍待明确答复。目标未达，不标完成；新GPU smoke/full1000/30评测均NOT RUN。审计alignment/v13/orchestration/evidence/budget_blocked_audit.json。

# v13：CPU完整流程核验通过，GPU预算待定

CPU6871975完成4秒：旧60条/30对真实记录复现、六类合成错误拒绝；141源冻结，未授权提交在Torch/sbatch前被拒绝。新GPU smoke/full1000/30评测均NOT RUN，无新loss/成功率。入口[CPU_findings](orchestration/CPU_findings.md)。

# v13: CPU preflight passed; no GPU budget authorization

Actual CPU checks passed:127 frozen parent/new sources match; coefficient0.00015734272222998343 reproduced from fixed first-sample gradient ratios; all Python syntax and batch syntax accepted; unapproved launch rejected before importing Torch. Evidence: evidence/CPU_preflight.json.

GPU smoke16, full1000 and new30 development rollouts: NOT RUN. No GPU job submitted. A two-hour additional ceiling is pending the user answer; it is separate from actual prior17944GPU-seconds, not an automatic reset. Full stage additionally requires actual smoke restore/gradient/native-sampling and cost admission. All methods remain independent C0 initialization.

Current control evidence remains v12 completed60 valid cases: clean10/10 versus8/10; OOD11/20 versus10/20, conditional descriptive interval[-10,+20]pp. No large credible OOD-near-clean improvement has been shown.
