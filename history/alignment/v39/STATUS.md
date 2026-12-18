# 最新：20k配对评测及录像审阅均已完成

80条有效rollout完成；P控制clean0/10、Theia2/10，两组OOD均0/30，未观察到OOD净收益。全部十任务的20条clean录像固定帧均已实际AI查看，包含两条成功案例；无人工审阅或统一根因结论。基础控制能力弱、全零地板效应不能证明两种方法等效。

先前独立锁定的50k匹配训练及motion20k继续实际运行，不以本次开发结果改配置。原v3/v4正式结果保持不变。

[真实完成结果](/path/to/Conv_AI/alignment/v39/completed20k_review.md) · [全部十任务录像观察](/path/to/Conv_AI/alignment/v39/diagnostics/clean20k_review_v1/findings.md)。

---

# 最新：20k固定80条评测与配对统计全部完成

P无对齐clean0/10、Theia2/10；两组光照/背景/传感器均0/10，OOD均0/30。Theia仅clean任务6、7新增成功，未观察到OOD净收益。弱基础能力和全零地板效应不能作为等效或无未来信息的证明。全部真实520-step失败保留。评测分配6.608611GPU小时；严格初始化、RNG和80条来源核验通过，CPU7097817完成五模型配对统计。

原先根据clean曲线准入的v46两组50k继续，未依本次OOD调参或重新选checkpoint。CPU7098883只提取全部十任务既有clean录像固定帧；实际图像审阅仍pending。[完整完成报告](completed20k_review.md) · [80条原始视频与结果](continuation_results/rollouts.csv) · [五模型对照](../paired_head_comparison_20261115/findings.md)。

---

# 最新：固定开发评测已记录77/80条，存储未来占用核算完成

UTC：2026-11-16T00:59:33.506771+00:00。只读取完成数量，未根据部分成功率改配置或挑案例；全部完成及证据核验后由已锁CPU7097817汇总配对比较。50k匹配训练及motion20k继续，不重复已完成rollout。

CPU7098146已完成314秒：共享目录实测342.186GB；枚举尚需35,608个逐帧/视角教师缓存，结合全部在途endpoint、五条管线同时临时保存和5GB视频/结果预留，总预测390.952GB/400GB。预测是有假设的资源安排，不是未来峰值实测。保留当前固定计划，暂不额外下载模型或启动新大缓存实验；不删除旧结果。

[存储核算全文](/path/to/Conv_AI/alignment/storage_forecast_20261116/findings.md)。

---

# 最新：两组20k完整核验完成，固定80开发评测已启动

同142窗/71episodes，无对齐动作FM 0.109089716、Theia 0.101478555（低6.977%），50/71 episodes较低，21较高；辅助cosine loss 0.569088184。全部原始曲线已AI实际查看，视频验证未测。两组各40固定开发案例前10作业7094662/63已RUNNING，新闭环成功率仍未完成。

自身15→20k两组验证仍改善18.296%/19.812%，据clean曲线已另准入v46两组相同配置、等预算50k，不使用本轮20k OOD成绩准入；16恢复资格和独立CPU核验先行，旧20k权重/评测不改写。[20k匹配结果](matched20000_findings.md) · [实际曲线](learning_at20000/curves.png) · [50k新准入](../v46/decision_after20000.json)。

以下保留历史快照。

---

# 最新：两组15k已独立核验，20k正在运行

同142窗FM无对齐0.133518、Theia0.126551（低5.22%），45/71 episodes较低、26较高；辅助cosine loss0.577632。训练/验证曲线已生成并查看，未测得新闭环成功率，不把loss下降当OOD收益。

[15k实际报告](matched15000_findings.md) · [全部真实曲线](learning_at15000/curves.png)。原配置20k和后续固定40例/组开发评测继续。

以下保留历史。

---

# 两组 10k 已完成；15k 正在运行

各组 10k 更新及独立 CPU 核验均完成。142 窗口 FM 无对齐 0.162477、Theia 0.149107，50/71 episodes 更低，21 更高；Theia 辅助 cosine loss 0.586527。不是闭环成功率。后续固定 20k / 各40开发评测保持原协议，当前新闭环 not run。

[10k 配对结果与曲线](matched10000_findings.md) · [实际执行器](continuation_controller_status.json)。

以下保留历史快照。

---

# 两组恢复资格及CPU核验完成，10k主段已实际更新

GPU7085112/7085120各COMPLETED0:0/536秒，16主更新+2恢复探针；CPU7085113/7085121各COMPLETED0:0/92秒。源5k的142验证窗精确复现，529张量/optimizer/RNG/原生采样通过。主7085114/7085122从各自原5k开始，首16条均精确复现资格，正在实际更新。尚未完成10k/20k或新闭环，不把资格点当控制收益。

[续训报告](continuation_findings.md) · [无对齐资格](semantic_control_5016_continuation_verified.json) · [Theia资格](semantic_theia_5016_continuation_verified.json)

以下保留历史快照。

---

# 两组5k已完成并核验，原配置续训20k已提交

相同142验证窗：无对齐FM0.228832，Theia0.222127（−2.93%）；46/71 episodes较低，aux cosine loss0.604336。后半段验证仍改善，未证明平台或OOD收益。已实际查看曲线并决定保持配置继续。

独立CPU预检7085111已COMPLETED0:0，核对106个锁定源码/证据及40个案例；两组恢复资格7085112/7085120已RUNNING，后续10k/15k/20k依赖资格及逐段CPU核验。实际闭环仍not run，不能把排队算完成。

[本轮决定与进度](continuation_findings.md) · [5k曲线](review5000_results/curves.png) · [续训方案](continuation_training_plan.json)

以下保留历史阶段快照。

---

# 中期实测：两组2500步验证已完成，主5k继续

同142窗/71 episodes：结构控制FM0.306012，Theia0.308831（+0.92%），Theia较低25、较高46个episodes；aux cosine loss0.651318。前2500窗口序列一致，已访问308 episodes/2477不同窗口。没有拟合优势或新OOD证据，不调参，继续固定5k。[原始点和全部配对](milestone2500_findings.md)。

以下为此前已完成阶段。

---

# 当前：完整资格和部署通过，两组独立5k已实际训练

CPU7082234 COMPLETED0:0/82秒；GPU部署7082855 COMPLETED0:0/186秒。529张量恢复、动作与Policy/IPC逐位一致、P保留/teacher移除、counter/cache/RNG重置均通过。资格成本0.975 GPU小时。

7082611/7082613已真实产生动作更新，首16条各精确复现资格，独立C0起步。两组目标5000，独立CPU7082612/14和同范围审阅7082615已排依赖；主训练未完成、新闭环0。

四训练窗512动作FM为0.085667/0.107510，Theia辅助loss0.954500仍弱。不能把资格通过当语义对齐充分或OOD收益。[完整实测](qualification_findings.md)。

以下保留各阶段历史快照。

---

# 最新：两组smoke16真实完成，smallfit512已运行

7082229/7082231均COMPLETED0:0，各734 GPU秒，合计32主更新+4恢复探针。动作对P梯度均2.240356，两个head/P初始SHA一致；全参数/优化器/RNG精确恢复、原生8×7四步采样重复一致通过，Theia组禁止标签teacher回调时仍完成采样。

各512步小样本拟合7082230/7082232已RUNNING，完整独立CPU7082234等待。smoke不是完整训练或控制收益；主5k/新rollout均not run。[真实凭据](smoke16_completed.json)。

CPU7082330已完成13秒、0GPU：固定142窗教师重复当前cosine外部0.947749、腕部0.814963，不能视未来目标全无变化或代表学生水平。[全部样本与限制](teacher_change_findings.md)。

以下保留各阶段历史快照。

---

# v39 当前：两组成对资格训练已提交

semantic_control smoke16=7082229，smallfit512=7082230；semantic_theia smoke16=7082231，smallfit512=7082232。各smallfit依赖本组smoke成功；独立CPU7082234等待两组smallfit。只把调度状态和已写结果算实际进展，当前主训练和新闭环尚未开始。

两组都让全部八层视频特征经过同一768维P供动作读取；只有Theia组增加H8监督。此实验有自己的同结构控制，不改变v37/v38的冻结合同，不预先宣称结构有效或原实现有错误。

以下为固定方案和边界。

---

# v39：动作直接读取对齐坐标的成对实验

状态 planned。两组相同随机完整动作头、相同768维视觉通道，区别只有H8 Theia cosine监督0.1与0。先做各16步与各512步固定四窗口拟合、完整恢复和无教师标签推理，再决定主训练。当前没有训练/成功率结果。

旧v37/v38训练继续，其源码/checkpoint/协议不改写。新路径是实验假设，不把原监督projector判为代码错误，也不把过去小残差无收益解释为精度故障。

训练只用clean LIBERO-10，308训练episodes，71保留验证episodes/142窗口；发布视频C0见过libero_all。两组都保留P供动作使用，教师只用于训练损失。未来token、两相机和原生动作接口保留。RGB+2代表压缩未来组的限制仍在。

[冻结方案](experiment_plan.json) · [方法映射](METHOD_MAPPING.md) · [作业](jobs.json)
