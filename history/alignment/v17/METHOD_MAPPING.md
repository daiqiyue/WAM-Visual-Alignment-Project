v17已完成240条有效开发rollout（新160＋旧80），三seed：clean两组29/30，OOD增强55/90→memory61/90（+6.67pp；各seed+10/+6.67/+3.33pp），描述区间[-2.22,+16.67]含0，距clean仍28.89pp。主审计6899876/15秒、配对6899881/8秒完成；v17实际38550GPU秒含独立诊断。140预留未提交，目标未达。入口alignment/v17/completed_findings.md；以下历史快照保留。

v17 四个新增固定5000训练已全部COMPLETED并通过实际恢复终审；三seed全曲线CPU6896863完成17秒，辅助／扰动loss改善，clean后期方向混合。四个160开发评测GPU6899872/73/74/75已真实RUNNING，成功率尚未汇总；旧seed0的80条复用。主CPU6899876／配对CPU6899881等待原评测，140预留未提交。入口alignment/v17/training5000_findings.md；目标未达。以下历史快照保留。

v17 三 seed 的真实3500步CPU/曲线完成（6898836/110秒）：三seed光学、背景和光度动作误差及memory误差均低于匹配对照，clean差异小且方向混合；尚无新闭环结果/收敛结论。四个固定5000训练继续，原160开发评测仍待完整恢复审核，140预留未提交。入口 alignment/v17/training3500_findings.md。目标未达；以下为历史快照。

v17三seed真实2500中点CPU/曲线完成（6898274/28秒）：memory与背景/光度动作指标改善，clean/官方光学小幅差异跨seed混合，无新控制成绩/收敛结论。各2500动作更新/2429有效视频、308EP/1987窗口，六组顺序/增强像素一致。四个原定5000训练继续，新增160评测和140预留未运行。入口alignment/v17/training2500_findings.md，目标未达。以下为历史快照。

v17三seed真实2000步CPU/曲线完成（6898034/28秒）：memory误差继续降低，背景/光度动作loss低，clean/官方光学匹配优势不稳定，仍无新控制成绩。各2000更新/1940有效视频、308EP/1987窗口，六组顺序/增强像素相同。额外旧checkpoint诊断6897892/290GPU秒完成，240指标精确重现；不解释为失败因果，不改训练。四个固定5000继续，新增160评测/140保留均未运行。入口alignment/v17/training2000_findings.md。目标未达，以下历史快照保留。

v17三seed真实1000步CPU/曲线已完成（6897554/79秒）：memory误差低约4.5%–5.2%，各seed clean/光学/背景动作FM均小幅更低，视频略高；仅更一致的离线进展，无新控制收益/收敛证明。各1000更新覆盖308EP/999窗口，六组顺序/增强像素相同。四个既定5000训练继续，160评测未运行。入口alignment/v17/training1000_findings.md，目标未达。以下历史快照保留。

v17三seed真实500步验证/CPU曲线已完成（6897366，43秒），seed0只读复用：memory误差各低约1%，动作差异小且混合，seed1/2 clean略高；没有新控制收益/充分收敛证据。各500更新覆盖308示范/500窗口，六组序列/增强像素完全相同。四个固定5000训练继续，新增160评测未运行。入口alignment/v17/training500_findings.md，目标未达。以下为历史快照。

v17四组完整5000训练已真实开始更新，前16步全部精确重放各自独立C0 smoke（CPU原始log核对已保存monitoring/full_first16_CPU_replay.json）。四张H100作业6896795/6896797/6896801/6896803继续，尚未完成5000/新增160评测，success rate为空；原seed0完整80条复用。入口continuation_full_prefix_passed.json。目标未达，140保留未运行。

v17四组16步smoke已实际完成并通过CPU终审（每seed636GPU秒，共1272秒；参数/全部loss恢复、锁定状态、native采样通过）。seed1/2×无对齐/memory0.1的四个独立C0固定5000训练已在四张H100并行RUNNING：6896795/6896797/6896801/6896803。新160旧开发评测尚未运行，成功率为空；seed0既有80条复用。140保留未提交，目标未达，GPU小时无用户上限。入口alignment/v17/smoke_completed_findings.md、continuation_full5000_running.json。以下为历史快照。

# Method mapping: v17

Same v16 two-arm comparison, replicated with training seeds1/2; no new alignment mechanism. Native published C0 action expert with rank8 action/video LoRA and eight residual video-depth readers (layers0,4,8,12,15,19,23,27 + base H17). Eight actual memories feed the eight original cross-attention blocks; current RGB/instruction plus future Gaussian slots. Clean and augmented action FM share action/video noise, no GTfuture action input; valid GTfuture only for original video FM.

Memory0.1 minimizes exact v8 per-token relative FP32 MSE to detached clean student memories, normalized by detached clean channel energy and averaged over eight memories. No external teacher, new projector or online teacher. This is self-consistency, not a claim of original S-VAM/Robust-WAM/AGRA reproduction. Auxiliary gradients reach actual video LoRA/readers, action FM reaches native action LoRA.

v16 objective/data/cache modules imported verbatim. New code only adds seed-aware paths/provenance/admission and submission; native evaluator changes only checkpoint initialization seed and path/status seed labels. Physics renderer, policy RNG7, chunk8, max520 and four-step native action sampler unchanged. All extra seed runs begin fresh C0, never inherit smoke or previous models. Reuse seed0 independently audited80. See README.md for limitations.

## 已完成的CPU录像诊断（未改训练）

CPU6897186完成41秒，复用v16的16个视频，事前选定全部3增/1损和4个共同背景失败，AI查看77个实际帧、3个终止后空格，human review=0。收益片段主要与第二物体/后续子任务完成一致；背景失败包含目标选择和较早抓取/搬运问题；clean009损失发生在已提杯之后。仅为稀疏录像观察，不宣称完整轨迹、碰撞、注意力、相机依赖或future表示因果解释。入口diagnostics/v16_fixed_video_review/report.md，所有源视频和截图哈希保留。

原5000训练与160开发评测DAG不变。CPU学习曲线分析只读取已经预定的500/1000/2000/2500/3500验证和checkpoint，保留全部seed原始点；辅助watcher只提交CPU报告，绝不提交新的GPU训练/rollout。入口monitoring/milestones/，实际运行状态仍由Slurm和原始模型status确认。尚无新控制成功率。

后续Theia复用CPU检查6897547已完成198秒：30固定窗口的原生教师RGB提取、784 patch时间/相机布局、缓存命名隔离通过。旧tuple教师直接接新dict loader会在编码前报ValueError；只影响尚未实施的复用，不影响旧v11或无外部教师的v16/v17。适配器未接训练、Theia实际编码/收益未运行。入口diagnostics/native_teacher_contract/report.md；不触发新GPU。

新增只读表示漂移诊断已通过CPU6897891/2秒并在单H1006897892实际RUNNING：固定既有v16两组seed0的0/1000/5000状态与20验证窗口，比较自身clean目标和固定C0 H17参照、实际多层memory残差；尚无结论。新训练0/rollout0，不改四个v17既定训练或评测。额外GPU费用最终单列，不能漏进主cohort账目之外。入口diagnostics/feature_drift/README.md。

三seed配对统计已在新增评测前固定，CPU6898729完成4秒通过数值检查；未来CPU6898730依赖原完整训练调度，只在原240主审计成功后分析。按seed与task两个交叉因素配对重采样、保留每seed原始分数和全部gain/loss，分解clean退化与OOD进步，额外290GPU秒单列。无新GPU/rollout，当前真实统计仍未运行。入口evaluation/paired_analysis/README.md。

仅CPU补充：diagnostics/fixed_C0_feasibility/feasibility.md 记录固定C0参照的源码可行性和实际尚未验证门槛；没有选择或提交此新方法。四个既定5000及160开发评测不改。已有审计确认原action/video LoRA共288张量均为FP32，不能把native BF16误称为LoRA优化全BF16。

CPU训练曲线补充已完成：6899987/12秒，原始30000更新点与200步均值同时保留，入口monitoring/training_components/report.md。不是S-VAM蒸馏loss，也不据此追加训练。
