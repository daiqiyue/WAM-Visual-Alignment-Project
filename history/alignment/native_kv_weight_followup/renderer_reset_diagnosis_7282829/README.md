## 2026-11-24T13:16:46.901130+00:00 实测诊断完成，限定合格节点的原评测恢复已提交

GPU7283401实际COMPLETED0:0/449秒。A/B继承原环境且Python hash sentinel不同，C/D设PYTHONHASHSEED=0且sentinel相同；四条件均各4次reset精确通过，共16次。对应的31项可用场景数组、编译XML和OpenGL元数据均相同；Python随机状态未被reset消耗。本分配未复现之前图像差异，不支持将hashseed变化当作原因；原两次失败的GL/场景数组未保存，不能补造或确认GPU/驱动因果。

该分配为compute-node，GL4.6 NVIDIA615.71.09、4x采样、24-bit深度。诊断无策略模型/动作推理/训练；16次reset不是任务成功数。449秒加入实际基础设施费用。

实际新GPU7284009当前PENDING，固定到该已测节点、ICE/coc/ece，原8CPU/96G/H100/40分钟不变；节点相同不保证下一物理GPU相同，新分配仍必须完整通过原canonical reset、C0前缀、checkpoint、IPC和逐trial检查。不称为已找到根因或全局修复。生产环境不新增PYTHONHASHSEED，模型、随机规则、140案例及评分代码均不改。

新CPU调度7284010与监督7284011实际RUNNING，分别记录controller_admission_7284010.json、supervisor_admission_7284011.json。qualified_resume.py只将未完成shard3–6提交到该合法节点/队列，并保留已准入请求，防止旧监督自动迁回不含该节点的COE。原监督body SHA9521ce4aa0fc81b2e56f0fff2d36ca527bf91f6197fa22f93360b0e7767126b7和新入口SHA均记录；不能只引用旧83项而省略新增调度入口。0GPU范围fixture实际通过，拒绝重跑已完成shard0–2，原六个训练/资格/审核ID保持。

已有60条有效结果保留，剩余80OOD仍未完成。最近已完成费用：有效前缀评测3006秒 + 零动作失败842秒 + 诊断449秒 =4297秒；加训练相关8889秒共3.66278GPU小时。此为已完成分配小计，不含当前及后续未完成分片、复用对照或其他旧研究。

[实际四条件及场景比较](diagnostic_verified.json) · [真实恢复提交](qualified_resume_submission.json) · [代码与资格准入](qualified_resume_admission.json) · [已完成费用与未变的配对结果](../progress_readback/fixed_prefix_OOD040_20261124T131521Z/findings.md)。

## 2026-11-24T12:50:54.244297+00:00 已完成当前资产的只读仓库核对

当前basket.xml与11,112,400B的texture.png均与LIBERO仓库Git blob逐字节一致。此处只证明当前文件，没有失败分配当时的资产哈希，不能外推历史未变化。所查production_renderer/compact_video/isolated_render直接写入点均为结果/IPC路径；这是限定文件的检查，不能当作所有依赖代码及其他进程的全局证明。GPU7283401仍PENDING Priority，4个条件结果尚不可用。资源只读观察未发现满足4CPU+1H100+24GB余量的ICE节点组合，未调整请求或脚本。

[实际当前文件与Git哈希](CPU_asset_reference_audit.json)。

# 第二次零策略动作reset失败：诊断中

截至2026-11-24T12:46:30.279813+00:00，诊断GPU7283401实际PENDING。原策略评测已因严格gate失败终止；本轮目标仍进行中，未恢复未执行的80个OOD案例。

## 已确定的事实

GPU7282829在010-30节点、Slurm GPU1上第一个canonical clean reset发生RGB/wrist哈希不匹配，物理状态、proprio、指令完全一致；尚未加载策略，0scored rollout。GPU实际FAILED1:0/471秒，调度7282391及监督7282392随后正确报告终态并退出。此前同节点GPU3分配7282390四次reset和IPC均通过，并产生了20个已审核的有效OOD rollout。因此单按节点排除不足以证明根因。没有证据足以归因为动作协议、模型、驱动或某个GPU硬件缺陷。

已有60条有效结果保留：clean19/20，固定OOD前40为24/40；两个对照的OOD也24/40，共同10k为29/40。失败发生在策略前，不能记为额外任务失败，也不重跑有效策略失败。全部失败目录及日志保持原路径，另有归档。

保存数组的CPU图像比较显示，差异集中在篮子等高频纹理区域及少量边缘；相机/灯光/材质等编译场景参数在此前日志中未保存，现阶段无法判断是否存在差异。图像不同不是物理状态相同就能忽略的误差；原逐字节canonical gate未放宽。

## 已实际提交的GPU诊断

GPU7283401，1H100、8CPU、24GB、20分钟，实际状态见actual_diagnostic_job_observation.json。不调用模型加载、动作推理或训练。预先固定四个独立进程在同一分配上运行：A/B继承原环境，C/D仅固定PYTHONHASHSEED=0；各调用原reset_probe.run，最多四个canonical resets，遇首次不匹配仍保存实际错误并停止该条件。不补写缺失样本。

只在原观测保存后读取相机、灯光、材质、网格/纹理数组哈希、可获得XML和OpenGL状态；不额外render、不采样RNG、不修改场景。用于区分进程/场景构建与渲染的差异，目前四个条件的结果均unavailable，不能据此声称Python hash是原因或已有修复。原83科学源码SHA不变，诊断源及方案SHA另记。

## 费用与证据

此前失败7282034为371GPU秒，本次471秒，累计842秒，均0策略失败。只读费用脚本已扩展为显式登记所有失败/诊断分配，运行中的诊断不伪造最终费用。实际再次汇总原前40 OOD，四组计数和逐例配对完全复现；旧报表及源码快照保留，不追改旧时间点的费用。新的已完成前缀评测/失败费用3848秒，训练相关8889秒，合计3.53806GPU小时，尚不含该诊断及后续未执行分片，也不含复用对照或其他旧研究。

下一条状态命令：`squeue -j 7283401`。诊断完成后先读取四个实际summary和场景哈希，再决定保持原canonical协议的恢复方式；不根据成功率决定保留哪些案例。

[保存图像对比](saved_reset_comparison.png) · [像素统计](saved_reset_metrics.json) · [实际错误及归档](archive.json) · [提交前诊断方案](probe_plan.json) · [真实提交](probe_submission.json) · [更新的实际费用与配对](../progress_readback/fixed_prefix_OOD040_20261124T124442Z/findings.md)。
