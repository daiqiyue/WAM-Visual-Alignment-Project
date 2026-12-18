# v17 当前状态 · 已退出研究主线

2026-11-11 按用户要求撤下针对评测扰动设计的训练路线。本版本相关策略权重已删除。v14 的光度增强对照权重作为历史参考保留。v28 和 v31 原为只读诊断，无新增策略权重。历史结果、日志、录像和冻结源码快照保留用于审计。

[清理范围与实际执行记录](/path/to/Conv_AI/alignment/cleanup_20261111/README.md) · [当前视觉编码器对齐入口](/path/to/Conv_AI/alignment/VISUAL_ENCODER_ALIGNMENT.md)

以下保留旧状态快照。

---

v17已完成240条有效开发rollout（新160＋旧80），三seed：clean两组29/30，OOD增强55/90→memory61/90（+6.67pp；各seed+10/+6.67/+3.33pp），描述区间[-2.22,+16.67]含0，距clean仍28.89pp。主审计6899876/15秒、配对6899881/8秒完成；v17实际38550GPU秒含独立诊断。140预留未提交，目标未达。入口alignment/v17/completed_findings.md；以下历史快照保留。

v17 四个新增固定5000训练已全部COMPLETED并通过实际恢复终审；三seed全曲线CPU6896863完成17秒，辅助／扰动loss改善，clean后期方向混合。四个160开发评测GPU6899872/73/74/75已真实RUNNING，成功率尚未汇总；旧seed0的80条复用。主CPU6899876／配对CPU6899881等待原评测，140预留未提交。入口alignment/v17/training5000_findings.md；目标未达。以下历史快照保留。

v17 三 seed 的真实3500步CPU/曲线完成（6898836/110秒）：三seed光学、背景和光度动作误差及memory误差均低于匹配对照，clean差异小且方向混合；尚无新闭环结果/收敛结论。四个固定5000训练继续，原160开发评测仍待完整恢复审核，140预留未提交。入口 alignment/v17/training3500_findings.md。目标未达；以下为历史快照。

v17三seed真实2500中点CPU/曲线完成（6898274/28秒）：memory与背景/光度动作指标改善，clean/官方光学小幅差异跨seed混合，无新控制成绩/收敛结论。各2500动作更新/2429有效视频、308EP/1987窗口，六组顺序/增强像素一致。四个原定5000训练继续，新增160评测和140预留未运行。入口alignment/v17/training2500_findings.md，目标未达。以下为历史快照。

v17三seed真实2000步CPU/曲线完成（6898034/28秒）：memory误差继续降低，背景/光度动作loss低，clean/官方光学匹配优势不稳定，仍无新控制成绩。各2000更新/1940有效视频、308EP/1987窗口，六组顺序/增强像素相同。额外旧checkpoint诊断6897892/290GPU秒完成，240指标精确重现；不解释为失败因果，不改训练。四个固定5000继续，新增160评测/140保留均未运行。入口alignment/v17/training2000_findings.md。目标未达，以下历史快照保留。

v17三seed真实1000步CPU/曲线已完成（6897554/79秒）：memory误差低约4.5%–5.2%，各seed clean/光学/背景动作FM均小幅更低，视频略高；仅更一致的离线进展，无新控制收益/收敛证明。各1000更新覆盖308EP/999窗口，六组顺序/增强像素相同。四个既定5000训练继续，160评测未运行。入口alignment/v17/training1000_findings.md，目标未达。以下历史快照保留。

v17三seed真实500步验证/CPU曲线已完成（6897366，43秒），seed0只读复用：memory误差各低约1%，动作差异小且混合，seed1/2 clean略高；没有新控制收益/充分收敛证据。各500更新覆盖308示范/500窗口，六组序列/增强像素完全相同。四个固定5000训练继续，新增160评测未运行。入口alignment/v17/training500_findings.md，目标未达。以下为历史快照。

v17四组完整5000训练已真实开始更新，前16步全部精确重放各自独立C0 smoke（CPU原始log核对已保存monitoring/full_first16_CPU_replay.json）。四张H100作业6896795/6896797/6896801/6896803继续，尚未完成5000/新增160评测，success rate为空；原seed0完整80条复用。入口continuation_full_prefix_passed.json。目标未达，140保留未运行。

v17四组16步smoke已实际完成并通过CPU终审（每seed636GPU秒，共1272秒；参数/全部loss恢复、锁定状态、native采样通过）。seed1/2×无对齐/memory0.1的四个独立C0固定5000训练已在四张H100并行RUNNING：6896795/6896797/6896801/6896803。新160旧开发评测尚未运行，成功率为空；seed0既有80条复用。140保留未提交，目标未达，GPU小时无用户上限。入口alignment/v17/smoke_completed_findings.md、continuation_full5000_running.json。以下为历史快照。

CPU6896763已完成3秒并通过282源/种子/原评测路径检查，条件调度6896764完成8秒。两组seed配对smoke GPU6896793/6896799实际RUNNING（已验证自有H100分配并stage只读C0）；四个5000 GPU6896795/97/6801/6803依赖各自smoke终审，尚未训练完成。新160开发评测未运行，成功率为空；曲线CPU6896863等待四个完整终审。目标未达。

# v17：固定配方的训练 seed 复核

v16已完成80条开发rollout：增强对照clean10/10、OOD18/30；memory一致性clean9/10、OOD21/30。三项OOD收益集中两个任务，clean退化一个任务。尚不足以认定稳定收益，目标未达。完整原始结果保留于alignment/v16/completed_findings.md。

本轮只补训练seed1、2，每seed各做增强对照和memory0.1，四个模型全部独立从发布C0开始，固定5000更新。沿用v16原函数：v16.objective.update/validate和v16.data.Windows/AugmentedCache；不重新生成缓存。教师、loss权重、LR1e-5、batch1、主动作结构、video/action rank8 LoRA、八层读取模块、308训练episodes/1987不同窗口/5000访问、20固定验证窗口以及增强像素均不改。

发布C0基座各seed相同；新LoRA/残差读取模块的零输出初始化随seed变化，各seed的两种设置严格匹配。未来Gaussian/action/video FM噪声使用现有runtime.seed规则。初始功能严格等于native C0，并与seed0全部固定初始验证指标逐项比较。不能错误要求seed1/2的随机新模块参数哈希等于seed0；要求同seed两组与各自smoke/full相同。

每seed先两组各16更新smoke，真实检查梯度、无未来输入、原生采样、精确参数/全部loss恢复。CPU admission通过后，才允许各自独立C0的5000训练；前16更新严格重放自己的smoke。CPU再次检查336张量、optimizer有限、七个验证点、训练覆盖及锁定checkpoint等于实际恢复的全部状态。固定5000，不用开发成绩选择checkpoint。

四个模型全部完成并绑定后，才提交各40个旧开发案例，最多160条新增rollout。seed0现有80条只读复用，总表240条策略执行来自同40个case规格，不是120/240个独立物理状态。每次rollout重置counter/cache/RNG，policy seed始终7；训练seed和policy seed分开。两个模型同case起点和随机数规则配对，执行后状态自然分歧。真实520失败保留，不为改善成绩重跑。

预留140未提交；v3final不重跑，旧3278条正式结果/所有失败记录不覆盖。官方光学家族/强度已用于训练，本轮仍是已暴露开发子集，不称完整LIBERO-Plus或未见家族泛化。训练/验证episode独立不等于所有评测状态都没见过，C0见过libero_all，后训练仅LIBERO-10。

GPU小时上限已按用户指示取消。实际资源：ece/coe-ice/coe-gpu，单作业一张H10080GB、8CPU/96GB；四个完整模型可由Slurm按权限并行调度，不照抄多机配置。smoke45分钟/完整4小时/评测90分钟只是作业排程窗口。既有吞吐粗估新增约10.6分配GPU小时，不是承诺或上限；实际成本由sacct记录。模型和视频继续写共享存储，代码/日志写personal项目，不删除旧结果。

## 当前真实状态

完整实现冻结282份源，训练计划SHA256：beb2641f801629522f50c213dea780d1fd7273d22e9de990d3b348569ae0c8ff。
CPU preflight 6896763 / 条件调度 6896764 已提交；GPU smoke/完整训练/160评测尚待实际门槛通过，当前新success rate为空。排队不等于完成。

入口：training_plan.json、evidence/resource_snapshot.json、training_jobs/initial_submission.json、training_jobs/after_preflight.json（调度实际发生后生成）。后续模型绑定在evaluation/binding.json，最终表evaluation/{summary.json,by_case.csv,paired_cases.csv,success_rates.csv}。

## 已完成的CPU录像诊断（未改训练）

CPU6897186完成41秒，复用v16的16个视频，事前选定全部3增/1损和4个共同背景失败，AI查看77个实际帧、3个终止后空格，human review=0。收益片段主要与第二物体/后续子任务完成一致；背景失败包含目标选择和较早抓取/搬运问题；clean009损失发生在已提杯之后。仅为稀疏录像观察，不宣称完整轨迹、碰撞、注意力、相机依赖或future表示因果解释。入口diagnostics/v16_fixed_video_review/report.md，所有源视频和截图哈希保留。

原5000训练与160开发评测DAG不变。CPU学习曲线分析只读取已经预定的500/1000/2000/2500/3500验证和checkpoint，保留全部seed原始点；辅助watcher只提交CPU报告，绝不提交新的GPU训练/rollout。入口monitoring/milestones/，实际运行状态仍由Slurm和原始模型status确认。尚无新控制成功率。

CPU曲线监视session54957已实际退出143且原PID不存在，原因未知；不影响四个仍RUNNING的GPU训练。旧记录保留于monitoring/milestones/watcher_exit143.json。新增CPU-only Slurm监视6897463复用原500报告并等待后续既定点，不提交GPU或rollout。不要复活旧session或重复训练。

后续Theia复用CPU检查6897547已完成198秒：30固定窗口的原生教师RGB提取、784 patch时间/相机布局、缓存命名隔离通过。旧tuple教师直接接新dict loader会在编码前报ValueError；只影响尚未实施的复用，不影响旧v11或无外部教师的v16/v17。适配器未接训练、Theia实际编码/收益未运行。入口diagnostics/native_teacher_contract/report.md；不触发新GPU。

新增只读表示漂移诊断已通过CPU6897891/2秒并在单H1006897892实际RUNNING：固定既有v16两组seed0的0/1000/5000状态与20验证窗口，比较自身clean目标和固定C0 H17参照、实际多层memory残差；尚无结论。新训练0/rollout0，不改四个v17既定训练或评测。额外GPU费用最终单列，不能漏进主cohort账目之外。入口diagnostics/feature_drift/README.md。

三seed配对统计已在新增评测前固定，CPU6898729完成4秒通过数值检查；未来CPU6898730依赖原完整训练调度，只在原240主审计成功后分析。按seed与task两个交叉因素配对重采样、保留每seed原始分数和全部gain/loss，分解clean退化与OOD进步，额外290GPU秒单列。无新GPU/rollout，当前真实统计仍未运行。入口evaluation/paired_analysis/README.md。

仅CPU补充：diagnostics/fixed_C0_feasibility/feasibility.md 记录固定C0参照的源码可行性和实际尚未验证门槛；没有选择或提交此新方法。四个既定5000及160开发评测不改。已有审计确认原action/video LoRA共288张量均为FP32，不能把native BF16误称为LoRA优化全BF16。

CPU训练曲线补充已完成：6899987/12秒，原始30000更新点与200步均值同时保留，入口monitoring/training_components/report.md。不是S-VAM蒸馏loss，也不据此追加训练。
