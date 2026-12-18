UTC 2026-11-16T13:01:14.607244+00:00：两组50k与全部80开发rollout已终审完成。Clean均8/10；OOD无对齐8/30、Theia4/30（0新增成功/4新增失败）。本配置没有对齐收益，不自动扩seed或100k；旧失败/原协议保留。[完整结果](completed_evaluation_findings.md)。

UTC 2026-11-16T12:56:39.439802+00:00：当前shard状态累计记录80/80案例，GPU案例完成、仍待完整汇总核验。原起点检查中断都0策略动作；原checkpoint/源码/案例/RNG/严格guard不改，仅限定恢复未完成部分，真实策略失败不重跑。[恢复说明](recovery_startguard_20261116_v1/README.md)。

# 最新：Theia40k已完成，30k验证优势未保持

GPU7093582/独立CPU7093583均COMPLETED。两组40k固定142验证窗动作FM：无对齐0.07327462，Theia0.07387260（高0.816%）；71episodes中34较低37较高。Theia辅助loss仍下降，不能据此声称控制收益。全部原始曲线已AI查看，原30k结论保留作为历史点。

Theia50k7093584实际运行；无对齐50k已完整完成。固定50k预算和后续匹配闭环不改变，本次未新增rollout。[完整40k比较](matched40000_findings.md)。

---

# Baseline50k完整核验及真实学习曲线完成

GPU7085908/CPU7085909均COMPLETED0:0；该最后10k段15296GPU秒，独立CPU117秒。308episodes/37440不同窗口，完整optimizer/RNG/参数恢复和原生采样通过。固定142窗FM0.071195，较40k−2.838%，39/71episode较低32较高，探索性配对区间跨0；不是控制收益。Theia50k未完成，暂不跨预算比较，无新50krollout。曲线CPU120秒并实际AI查看，所有30000训练点/13验证点保留。

[完整50k结果](baseline50000_findings.md) · [真实曲线](learning_baseline50000_v1/results/curves.png)。

---

# 最新：两组30k匹配验证完成，Theia动作FM低6.102%

49/71episodes较低，9/10任务均值较低；原始反弹均保留，实际曲线已AI查看，无新OOD结果，固定50k继续。[精确来源和全部配对](matched30000_findings.md)。

---

# 最新：无对齐40k完成并核验，固定50k待资源

142窗动作FM从30k 0.087287404降至40k 0.073274622（低16.054%）；中间全部点保留。308训练episodes/31,648不同窗口。GPU及独立CPU完成，恢复/原生采样通过。这不是OOD收益。Theia匹配分支30k仍运行，双方50k与各40开发评测尚未完成。[完整40k证据](duration40000_findings.md)。

---

最新：Theia20k→20016恢复GPU及独立CPU均已完成，529张量/optimizer/RNG/原生采样/禁teacher回调通过。首main30k GPU7093580已RUNNING，原20k重新起步，不继承资格16步；30k/50k尚未完成。[真实续训启动](Theia_long_started.json)。共享最近326.35GB/400GB。

# 最新：Theia20k完整核验完成，匹配50k已准入

自身15→20k clean142窗FM低8.118%，45/71 episodes改善；末1k反弹6.428%，不能说收敛。比无对齐同期20k仍高7.245%，没有拟合优势。全曲线已实际查看，保留全部不利点。固定50k预算教师/层/头/LR/loss不变，CPU准入通过，16步恢复GPU7093578已运行，之后30k/40k/50k依赖CPU审计；不把排队视完成。原20k固定40开发评测另已运行，未用其成绩准入。[本轮完整决定](full_head_theia_admission_findings.md)。

# 最新：无对齐30k完成并独立核验，40k已运行

142窗FM从20k0.087657至30k0.087287（低0.422%），中间点波动，不能认定持续改善。308训练episodes/25216不同窗口，恢复/原生采样通过，无新闭环成功率。[全部真实点](duration30000_findings.md)。Theia50k仍未准入，需自己的20k审阅。

# 原20k已核验，路径修复/CPU审计通过，30k段已启动

2026-11-15T16:13:15.536569+00:00

GPU7085565归档FAILED1:0/581秒、CPU7085903收集FAILED1:0/94秒均保留。六个实际core路径CPU7085902通过；补续CPU7086079 COMPLETED0:0/53秒复用原16更新/2恢复探针，严格525参数/optimizer/RNG/采样/验证通过。主30k7085904已RUNNING，40k/50k依赖逐段CPU。Theia50k未准入，原v38尚在15k段。新50k闭环not run，不宣称OOD收益。资格20016 FM0.099797的反弹如实保留。

[说明和证据](README.md) · [恢复完成](qualification_recovery_completed.json)
