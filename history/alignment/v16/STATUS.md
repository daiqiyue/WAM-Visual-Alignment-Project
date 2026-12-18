# v16 当前状态 · 已退出研究主线

2026-11-11 按用户要求撤下针对评测扰动设计的训练路线。本版本相关策略权重已删除。v14 的光度增强对照权重作为历史参考保留。v28 和 v31 原为只读诊断，无新增策略权重。历史结果、日志、录像和冻结源码快照保留用于审计。

[清理范围与实际执行记录](/path/to/Conv_AI/alignment/cleanup_20261111/README.md) · [当前视觉编码器对齐入口](/path/to/Conv_AI/alignment/VISUAL_ENCODER_ALIGNMENT.md)

以下保留旧状态快照。

---

v16完整80条旧开发已完成且通过终审：无对齐clean10/10、OOD18/30；memory对齐clean9/10、OOD21/30。OOD三增零损集中两个任务，clean损失009真实520失败，尚非稳定普遍收益，目标未达。40组A/B及60组clean/OOD初始状态精确配对；19050分配GPU秒。入口alignment/v16/completed_findings.md；下一阶段固定配置补seed1/2（尚未运行），140保留未运行。以下旧进度为历史快照。

最新：training5000_findings.md。两组固定5000已完成并通过完整审核；80开发GPU6895899/6895900实际运行，尚无完整成功率。以下均为对应时刻历史记录。

最新实测3500步：training3500_findings.md；CPU6895014/87秒、6895015/11秒完成，固定5000继续，新成功率为空。以下为对应时刻的早期记录。

最新实测2500中点：training2500_findings.md；CPU6894480/29秒、6894481/9秒完成。两组固定5000仍在训练，新成功率为空。以下为对应时刻的早期记录。

最新实测2000步：training2000_findings.md；CPU6894305/134秒、6894306/12秒完成，离线动作指标混合。两组固定5000仍在训练，新成功率为空。以下为对应时刻的早期记录。

最新实测1000步报告：training1000_findings.md；CPU6893854/50秒、6893855/26秒完成，有限离线进展，固定5000继续，新成功率为空。以下为早期状态记录。

最新实测500步报告：training500_findings.md；CPU6893621完成并审核，固定5000两组继续。当前新闭环成功率为空，以下早期状态仅为对应时刻记录。

# v16：官方光学增强与实际动作 memory 对齐

本轮完整实现已冻结，259 个源文件/证据文件绑定在 `training_plan.json`，identity `1df3ce4522a35de21d9e11a3999a484122151cc3e9722bf58f83b45fbc346389`。旧 v3–v15 源码、checkpoint 与评测不改写。

两组 independent C0 / seed0：`native_official_aug`（memory weight0）与 `native_official_memory`（0.1）。同一原生 action expert、video/action LoRA、八组多层残差读取模块、LR1e-5、batch1、5000更新；仅辅助权重不同。clean 与增强各半动作FM，加原有clean videoFM。对齐八组真实actor memory，目标是自身clean分支stop-gradient；不是S-VAM生成未来目标，也没有外部教师。辅助梯度应进入video/bridge，不直接进入native action head。

CPU覆盖和5021条图像缓存已完成/审核：308训练episode、1987真实窗口、5000访问，20验证窗口来自10独立episode（原308/71划分不变）。重复窗口和噪声不计新示范。50%原v8光度增强、50%官方单外部相机光学算子；这是已知家族增强鲁棒性，不能称未见家族泛化。

## 实际进度

- CPU cache：completed，6892032/33/34/35；CPU admission6892036 passed。
- 完整训练/恢复/CPU审核/原生闭环/配对报告实现：completed，已冻结；不等于实验完成。
- CPU loader/preflight6892880：completed，142秒，passed。
- 条件调度6892881/6892919：completed；GPU6892917完成633秒、两模型各16步smoke；CPU6892918完成18秒/passed，全部恢复和native采样通过。
- 两组5000训练：实际RUNNING，增强6893179、memory6893181；各自重新从C0开始，不继承smoke权重。CPU6893180/82待终审。
- 新80开发rollout：not run，要求两组5000终审后绑定固定终点；旧开发每模型40，未运行成功率为空。

## 入口

`training_jobs/initial.json`及各条件阶段记录是实际job入口；`evidence/preflight.json`、`smoke_admission.json`、`full_<mode>_admission.json`是完成门槛。最终新结果在`evaluation/summary.json`、`by_case.csv`、`paired_cases.csv`、`report.md`，未生成前不算完成。

完整验证固定[0,500,1000,2000,2500,3500,5000]；保留[500,1000,2000,2500,3500,5000]。两组完整训练前16行须逐值复现各自C0 smoke，参数/全部loss/RNG恢复和原生动作重复推理须通过。闭环保留counter/cache/RNG/物理起点配对和520步真实失败，不按成功率重跑。

GPU小时无用户上限。实际已核实账户ece、QOScoe-ice、coe-gpu H100，分区16h上限；每模型1H10080，8CPU/96G；本轮单job操作时限smoke45m/full4h，非总预算。双模型训练与评测并行仅在实际调度允许时执行。checkpoint和大asset仍写团队共享空间，源码/日志在personal workspace。

旧v15完整开发：clean9/10、OOD17/30，匹配基线10/10、19/30，无净收益。旧2000步仅历史参考，不能与新5000组作单一loss的因果比较。目标未达；不预设新结果会变好、不自动扩到10k。

最新完成证据：smoke_completed_findings.md；两模型full实际状态及后续job见training_jobs/after_smoke.json。

完整训练首16行均逐项精确复现各自独立C0 smoke，证据evidence/full_independent_C0_first16.json。CPU原始曲线汇总6893227已条件排队，须两组5000终审通过。当前运行入口continuation_full5000_running.json；5000终点与新成功率仍未完成。

已复用v8保留协议140case及既有raw40-state数值审计；新metadata核对13份canonical执行清单，保留task/variant/init组合重叠0，未提交保留评测。原协议预先含旧视觉变体fallback；当前官方光学训练意味着不能称未见家族，训练/C0物理起点重合仍未知。入口diagnostics/reserved_reuse/report_corrected.md，仅为后续配置锁定后使用的元数据证据，不是新控制成绩。

终点checkpoint来源一致性CPU6895200已条件排队（both full admissions后）；只比较锁定5000与恢复测试latest的全部保存状态，不增加GPU/rollout、不改原评测调度。当前planned/pending，未宣称检查完成。

实际clean10 CPU6896198已完成/3秒：增强10/10、memory9/10，唯一配对损失clean_case009微波炉真实520失败，10起点/首观察/counter/cache/RNG/动作检查通过。OOD仍在运行，完整成功率为空；不重跑真实失败、不更换5000权重。证据evaluation/clean10_audit/report.md。
