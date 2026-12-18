UTC 2026-11-16T15:16:17.012375+00:00：20k GPU/CPU completed；首评测前锁名数字错误failed190s/0动作，局部CPU回归passed，修复首批GPU7114921与controller7114922已提交。

---

UTC 2026-11-16T13:02:03.060415+00:00：15k已GPU/CPU完整核验；20k作业7103675的排队TimeLimit按此前三段实测从5h降至3h，保留45.53%余量，目标/算法/依赖不变。无新训练预算上限，不取消重提。[执行回执](resource_request_20261116_v1/README.md)。

最新：DINO5k GPU7103669/独立CPU7103670均已COMPLETED，308episodes/4877不同窗口，完整340/optimizer/RNG/nextupdate/native采样通过。固定142窗动作FM0.00428582（比自身初始低1.224%），对齐loss0.996→0.190；不是OOD控制收益。10k等待实际资源，20k固定计划不改。实际曲线CPU7106865运行。[5k证据](duration5000_findings.md)。

---

最新读取：原5k重试已记录5000更新，作业尚RUNNING收尾，独立CPU7103670未完成。暂不算完整5k模型；原16资格前缀复现和科学配置不变。

---

# 重试主训练已实际更新；首16步资格前缀精确复现

GPU7103669在新节点H100实际运行，读取时已200次更新/5000，首16样本和action/alignment/video loss及grad_norm与资格记录精确相同。新GPU计算/同步预检通过，科学配置、独立C0、20k/140开发案例不变。当前5k未完成、无新rollout。

原7102891为CUDA初始转移失败，148GPU分配秒、0更新；失败证据保留。原本次提交遗漏既有问题节点排除表，重试已应用。只取消7个本分支无效PENDING后继；原jobs归档，新链已提交，其他项目不动。

[恢复说明/源绑定](recovery_gpu7102891/README.md) · [当前训练状态](outputs/dinov3_full5000_attempt1/warm_theia/seed0/status.json) · [当前作业](main_jobs.json)。
