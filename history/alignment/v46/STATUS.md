UTC 2026-11-16T15:16:17.012375+00:00：两组50k均GPU/CPU completed；80评测已提交，首20完成、后60running；完整成绩not run。

---

最新：无对齐P分支40k GPU/独立CPU均已完成，308episodes/31648不同窗口，142固定验证窗动作FM0.07962183，30k0.10175004（约低21.75%），37.5k反弹保留。这不是控制收益；Theia40k尚运行，两组50k按原锁定预算继续。[完整恢复与全部点](semantic_control_40000_continuation_verified.json)。

---

# 最新：两组30k完成并独立核验

同142窗Theia动作FM低6.934%，52/71episodes较低。中期波动保留，20k OOD0/30负结果不改写；无新闭环，继续已锁50k。[实际全部配对](matched30000_findings.md)。

---

主30k控制组已真实更新至至少20403，首16条精确复现资格，原20k验证精确复现。Theia主30k仍因实际MaxGRESRunMinsPerUser等待。没有继承资格16步，不把主30k/50k和新80闭环算完成。[真实启动](main_started_actual.json)。

最新：两组16恢复资格GPU及独立CPU均COMPLETED0:0，529张量/optimizer/RNG/nextupdate/原生label-free推理通过。资格验证两组反弹约17%，原始点保留，不称收敛。主30k7094778/7094786等待实际MaxGRESRunMinsPerUser，原20k重新起步、首16须精确复现资格。50k/新80闭环未完成。资格实际1083GPU秒（0.300833GPUh）。[全部凭据](qualification_findings.md)。

CPU预检7094775 COMPLETED0:0/122s，130冻结源码/证据、两个源20k权重SHA、8组续训路径/验证日程、308/71无泄漏和完整共享容量检查通过。两组恢复资格GPU7094776/7094784已实际RUNNING，主30k/40k/50k依赖各组资格与独立CPU；当前50k尚未完成、新80开发成绩为空。CPU监控7094842已RUNNING，接续7094879待afterany；实际QoS50提交限制通过只补CPU观察解决，0重复GPU。旧20k评测并行保留。
