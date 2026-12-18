最新：GPU7114895及独立CPU7114896均COMPLETED，完整声明范围通过；原失败489s保留。本目录0optimizerupdates/0rollouts。后续16更新已在[独立v64](../v64/qualification_verified.json)完成，主训练另从C0在[v65](../v65/README.md)执行。下文为提交时快照。

---

# Clean任务相关空间教师：真实C0接口检查

当前仅检查接口与梯度，不是已完成新策略训练。教师为冻结CLIP-L14 + SCLIP CSA核心末层端口，监督动作实际读取的当前外部相机196位置注意力。只用clean当前RGB及原任务指令。原Theia点监督、视频/动作flow matching及warm C0动作模块保持。

固定40 CPU/GPU标签精度比较、16 clean训练梯度窗口、20 held-out读出和去教师native sampler检查。固定原uniform系数0.00032764076018989034，不重校准。没有optimizer更新或新rollout；恢复训练资格尚未运行。

首GPU7114374在第一次KL计算中因目标缺batch维失败，489分配GPU秒；此前40标签精度/RNG检查通过，无优化器更新。原错误/源码/部分输出全部保留。独立执行修复只将[196] reshape为[1,196]；CPU7114684的40真实标签回归全部通过，概率逐元素完全相同、KL参考最大差1.19e-7、梯度差0。

修复GPU7114895已提交并运行；独立CPU7114896待其成功后执行。不因排队或运行宣称检查已完成。原完成CPU作业不能被Slurm接受为依赖的提交错误也保留回执；通过sacct核实CPU成功后才提交修复版。

[冻结原方案](plan.json) · [原失败](probe_failure.json) · [最小修复与影响范围](execution_batchdim_v2/failure_scope.json) · [实际CPU回归](execution_batchdim_v2/contract_completed.json) · [修复执行计划](execution_batchdim_v2/plan.json) · [作业](execution_batchdim_v2/jobs.json) · [前置全部40图CPU诊断](../v62/findings.md)
