# 最新：两组主训练5k已完整通过；新几何目标进入真实训练资格

v56两组5k的GPU/独立CPU全COMPLETED，340参数/optimizer/RNG/下一更新/原生无教师采样通过；每组308训练episodes/4877不同窗口，71独立验证episodes/142窗。CPU7111010完成110秒，全部10000训练点和7验证点曲线已实际AI查看。motion动作FM0.004255955，uniform0.004273901（−0.4199%，44/71 episodes较低）；但Theia变化图KL 1.555070高于uniform的1.552609，没有新增位置语义拟合优势。原20k计划继续，两个10k段已提交；v56新闭环仍0。[真实配对曲线与全部点](alignment/v56/learning5000_v1/findings.md)。

新v58 CPU7110854完成146秒：现有数据仅RGB/8Dproprio/动作，无完整物体状态或深度；不能伪造物体mask。20个clean训练episodes/60窗口/10任务的末端投影与全部面板AI核对完成。使用额外官方clean相机标定元数据、没有Plus状态/生成RGB；未来+2位移均小于1patch、均值0.219patch，不能把后续uniform比较称为futureanticipation因果效果。[全部图像/数据与限制](alignment/v58/findings.md)。

新v59只读GPU7110992已COMPLETED370秒：原生动作forward/RNG精确、全部参数指纹未变，几何目标梯度到动作实际H17/videoLoRA/action读取；移除teacher/capture/projector后原生采样重复精确。只用clean16窗口按预定规则校准λ0.00021384427546209826，20heldout窗口/10episodes只读未拟合；0策略更新/rollout。[实际GPU证据](alignment/v59/findings.md)。

新v60只准入原point、同mask uniform、kinematic三个独立C0的16训练恢复和四窗口512资格。CPU7111108完成128秒；point16 GPU7111170已实际更新至少10步，其他条件/恢复CPU在Slurm MaxSubmit槽位内继续提交，不取消其他项目、不自动GPU重跑。未准入主20k/新几何策略闭环；资格不能当训练收敛。[真实执行与差异](alignment/v60/README.md)。

raw50k两组首10各已完整COMPLETED；其余60按原协议已提交，没有完整80成绩，不依局部成功率改配置。新v57相机baseline30案例已全部真实完成、相机参数/原生IPC/起点guard通过；其他4模型各30已提交，完整150尚未完成。均新开发子集，非v3final/完整Plus/未见final。

Shared最新CPU实测369.931GB/400GB（2026-11-16T11:38:19.601020+00:00）；当前固定在途包含相机评测、几何probe和资格的条件预测391.697GB，不是未来实测峰值。每次保存/trial继续查整个目录，保留全部旧文件。C0发布模型见过libero_all，后训练仅clean LIBERO10，308/71episode-level划分不变。尚未获得可信接近clean的OOD收益，目标未达成。

---

# 最新：相机OOD配对评测已锁定并通过CPU预检

v57用于补齐原三方法没有直接测试Camera Viewpoints的范围缺口，不训练新模型。复用baseline、普通Theia、关系、跨视角、时间阶段5个锁定seed0/20k checkpoint。每任务固定最低/最高可用难度各一个相机变体（任务内分层、固定salt/name哈希选择、不看成绩），再加10个同官方row0物理起点clean参考，共150条新开发rollout。旧clean是row7/8，不冒充本轮匹配起点。[完整协议](alignment/v57/README.md)。

CPU7110520真实COMPLETED258秒：5个checkpointSHA、30官方案例/文件、238来源绑定和CLI导入通过。Shared最新实际367.754GB/400GB（2026-11-16T10:55:11.843521+00:00），新1.5GB预留通过；固定在途加本研究条件预测390.182GB，非峰值保证。baseline GPU7110591/7110592/7110593已提交，读取时PENDING；本轮新rollout0，实际GPU严格恢复/原生IPC/相机参数/起点guard仍需通过。其他4模型仅依baseline基础设施资格准入，不依成功率；不自动GPU重跑、不删旧文件。

原候选final库存未锁模型且没有执行，原文件/哈希保留；这20相机变体现在明确新开发曝光，未来final必须排除。[新增曝光清单](alignment/v57/development_exposure_addendum.json)。不将本轮称完整Plus、419相机变体全量或未见final，也不混入旧三视觉类表。

v56固定20k两组实际更新快照{'uniform_attention': 4050, 'motion_attention': 4550}；首16精确证明保留，尚未20k完成。raw50k首组闭环进度快照{'scratch_baseline': {'status': 'running', 'completed': 6}, 'full_head_theia': {'status': 'running', 'completed': 6}}，没有完整80结果；P50k/DINO20k继续原计划。目标仍未达成，不根据局部rollout改配置或宣称净收益。

---

# 补充完成：实际曲线、匹配验证与容量核对（2026-11-16T10:37:54.582705+00:00）

CPU7110241已COMPLETED94秒，DINO全部10000训练点/所有固定142窗验证曲线已生成并实际AI查看；317条未测video-loss保留空值，绘图不填补。原CPU7110174失败与部分产物保留，修复仅绘图，无模型重训。DINO5k→10k对齐loss0.190366→0.152434，动作验证FM反而+0.323%，不能据教师拟合声称控制改善。P结构40k Theia验证FM0.07646470，无对齐0.07962183（−3.965%），71episodes中46较低25较高；P50k/闭环仍待完成。[新曲线与真实原始点](alignment/completed_review_20261116_v2/findings.md)。

raw双方50k已GPU/独立CPU完成，原固定配对80开发rollout首组7110214/7110215已提交、读取时PENDING，不算评测完成。v56两组当前实际更新3240/3560（读取快照），继续固定20k而不改科学配置。共享整个目录新实测367.727GB/400GB（2026-11-16T10:36:21.963954+00:00），保留全部旧文件；在途写入继续按总目录检查。未获得可信接近clean的OOD收益，目标仍未达成。

---

# 最新：原三方法已完成；动作读取位置主实验实际运行，raw两组50k通过恢复

关系蒸馏、跨视角软对应、跨示范时间阶段对齐各已完成20k和140开发案例。OOD依次65/120、62/120、70/120；匹配无对齐68/120、普通Theia62/120。时间阶段仅净+2且clean少1/20，尚无稳定可靠净收益；不重复旧正式v3评测。[原三方法结果](alignment/THREE_CLEAN_ALIGNMENT_RESULTS.md)。

新v56 uniform/motion两组已从独立C0实际运行全clean20k试验，读取时分别3140/3380次更新；两组首16均精确复现资格测试。教师缓存只读、无新增编码/特征写入，cache-hit与RNG检查实际通过。不是RGB增强、不是将Plus画面/扰动加入训练。后续段4h申请在允许范围；当前两个3h GPU继续运行，在线TimeLimit修改被Slurm拒绝，不因观察超时重启。[实际运行](alignment/v56/README.md)。

v56评测入口初次CPU导入120秒超时保留；CPU7109706再次实际49.537秒成功，264源码绑定和140案例核对通过。原超时原因尚未确定；这不是GPU恢复或rollout完成。两个锁定20k模型完成并独立恢复后，各执行140固定旧开发案例，当前新v56 rollout0。[入口证据](alignment/v56/closedloop/preflight_completed.json)。

v45运动RGB加权20k全部140新开发rollout已完成：clean20/20、光照34/40、背景13/40、传感器19/40，OOD66/120（55.0%）；弱普通Theia62/120，无对齐68/120。相对无对齐4新增成功、6新增失败，没有整体超越，不追加该分支预算。[完整结果](alignment/v45/completed_evaluation_findings.md)。

raw随机多层动作头两组50k已GPU/独立CPU全部完成；142窗FM无对齐0.07119505、Theia0.07194295（+1.0505%），34/71 episodes较低、37较高。教师拟合不能代替控制收益；原锁定80条配对闭环由既有执行器推进，不新增100k。P两组40k与DINO10k也已实际完成，CPU7110174正在分析曲线及重新扫描容量。[raw50k证据](alignment/v42/matched50000_findings.md)。

训练仅clean LIBERO10的308 episodes，71独立post-training验证episodes/142窗，发布C0曾见过libero_all。评测为对应Long的光照/背景/传感器旧开发子集，不是完整Plus或未见final。共享目录最近已完成实测363.607GB/400GB，固定在途条件预测388.682GB并非未来峰值保证；保存与每个trial继续检查总目录，不删除旧文件。目标未达成。

---

# 最新：无对齐随机动作头50k完整核验；DINO独立主训练恢复

raw多层随机动作头无对齐基线50k已GPU7085908/CPU7085909全部完成；最后10k分段4.249GPU小时，308训练episodes/37440不同窗口。所有参数、optimizer/RNG/下一更新、原生动作采样和无教师路径通过。固定142验证窗FM0.071195，相对40k低2.838%，71episode中39较低32较高，探索性区间跨0。真实30000训练点/13验证点曲线CPU120秒完成并实际AI查看；不称已收敛或控制改善。匹配Theia50k未完成，无新50k闭环。[50k报告](/path/to/Conv_AI/alignment/v42/baseline50000_findings.md)。

DINO20k分支原148秒/0更新CUDA设备不可用失败已保留；重试7103669在H100实际计算/同步通过，首16步样本及三项loss/grad_norm逐位复现C0资格记录。读取时1990更新/5000，科学配置/独立C0/20k/140案例不变，5k未完成。只取消7个本分支无效PENDING后继，现有排除表应用；其他项目未动。[恢复实证](/path/to/Conv_AI/alignment/v51/recovery_gpu7102891/README.md)。

新clean动态子空间已CPU拟合与诊断完成，308训练episodes/616窗口拟合rank32，验证与OOD未参与拟合。冻结后旧30同状态配对诊断虽然cosine更高，背景/传感器归一化误差和场景配对更差；混合改善保留，rank32不准入策略训练、不扫rank，新策略更新/rollout0。不能称已证实控制退化或普遍否定子空间。[全部新候选证据](/path/to/Conv_AI/alignment/v52/findings.md)。

从头动作头更长训练的实际吞吐/采样覆盖CPU核算完成；100k只是未准入方案，25k分段含20%余量估计15.86小时接近16h上限，条件并发保存峰值可超过400GB。先完成当前匹配50k闭环，再用真实后期验证和容量决定，不因loss小幅变化或旧OOD结果自动加步数。[成本和容量证据](/path/to/Conv_AI/alignment/training_capacity_20261116/findings.md)。

共享目录最新本项目实测354.956GB（2026-11-16T05:31:14.255957+00:00），低于400GB。固定在途+DINO及新CPU资产条件预测约396.982GB，不是未来峰值实测；保存前持续实际检查。新图表/basis在共享，代码/小报告在personal。原三新方法20k结果和v3/v4证据保留。目标未达成，本轮无新增闭环结果。

---

# 最新：30k匹配验证完成，新DINOv3 dense patch检查已实际更新

raw多层随机动作头两组30k均已GPU及独立CPU完成：同142窗，控制0.087287404、Theia0.081961520（低6.102%），49/71episodes较低、9/10任务均值较低；所有原始曲线已实际AI查看。P结构两组30k也完成：控制0.101750038、Theia0.094694764（低6.934%），52/71episodes较低。保留中间反弹、20k负结果，不把拟合改进称为OOD收益；固定50k不变，暂无新50k闭环。

DINOv3密集patch同状态诊断GPU200秒完成：350张去重图像/351含重复前向、300行；首图重复差0且RNG不变。光照/传感器部分指标改善，背景没有一致改善；传感器外部配对检索39/50 vs Theia28/50，不是控制或语义准确率。全部结果保留，已实际查看图表。

据此只准入teacher-only小样本：保持warm-native动作头、H17、0.1 cosine、动作/视频FM和学习率，独立C0。两组16步GPU643/516秒、CPU17/20秒全部完成；340张量/optimizer/RNG/无教师原生采样通过，原Theia控制首16步精确复现，对齐梯度实际到达动作读视频LoRA。DINO512 GPU7102121已RUNNING、CPU7102127等待，512独立重新C0，不继承16步；主训练未准入，无新rollout。教师按需计算、64项CPU RAM、不写磁盘特征，以免新增十余GB缓存。

最新全目录实测349.545GB（03:29Z）；固定在途计划加DINO诊断1GB及新资格2GB预留的条件预测393.952GB/400GB，仍保留保存前实际检查。预测不是未来峰值实测，不删除旧结果或下载新模型。

[raw30k匹配结果](/path/to/Conv_AI/alignment/v42/matched30000_findings.md) · [P30k结果](/path/to/Conv_AI/alignment/v46/matched30000_findings.md) · [DINO诊断](/path/to/Conv_AI/alignment/v49/comparison_findings.md) · [真实16步资格证据](/path/to/Conv_AI/alignment/v50/smoke16_findings.md)。

---

# 最新：运动加权10k已完成，真实训练/验证曲线已查看

GPU7092962完成7474秒、独立CPU7092963完成113秒；308训练episodes/9452不同窗口。相同142窗：无对齐动作FM0.004303638、普通Theia0.004328147、motion0.004312025。motion相对普通Theia低0.3725%，45/71验证episodes较低、26较高；共同均匀教师读出loss反而高4.147%。尚无motion本轮OOD成绩。

全部340张量、optimizer/RNG/下一更新和原生无标签/权重推理检查通过。CPU7099381完成三组30,000个已提交训练点和全部可比验证曲线，并已实际AI查看；训练均值微降，动作验证没有一致后期改善，教师读出仍改善。自身5k→10k动作验证+0.302%，教师读出-16.978%。缺失的早期142窗点不插值，20窗不混入。

15k训练7092964已实际运行，固定20k/140开发案例不变；其他两组50k匹配训练继续。原20k P两组80条开发结果和负结论保留，不将这条warm-native motion分支与P分支混称。

[最新10k统计](/path/to/Conv_AI/alignment/v45/review10000_v2/findings.md) · [真实学习曲线](/path/to/Conv_AI/alignment/v45/learning10000_v1/results/curves.png) · [曲线说明与全部原始点](/path/to/Conv_AI/alignment/v45/learning10000_v1/findings.md)。

---

# 最新：20k配对评测及录像审阅均已完成

80条有效rollout完成；P控制clean0/10、Theia2/10，两组OOD均0/30，未观察到OOD净收益。全部十任务的20条clean录像固定帧均已实际AI查看，包含两条成功案例；无人工审阅或统一根因结论。基础控制能力弱、全零地板效应不能证明两种方法等效。

先前独立锁定的50k匹配训练及motion20k继续实际运行，不以本次开发结果改配置。原v3/v4正式结果保持不变。

[真实完成结果](/path/to/Conv_AI/alignment/v39/completed20k_review.md) · [全部十任务录像观察](/path/to/Conv_AI/alignment/v39/diagnostics/clean20k_review_v1/findings.md)。

---

# 最新完成结果：动作可见P两组20k的80条开发评测

无对齐P控制clean0/10、Theia监督2/10；两组OOD均0/30，三个类别均0/10。仅clean任务6、7出现新增成功，没有观察到OOD净收益。所有8个GPU和严格汇总/后继/配对CPU均COMPLETED0:0。全零bootstrap区间不能解释为总体等效，当前clean能力也不足以充分检验OOD鲁棒性。

相同40案例的raw随机头无对齐clean5/10、OOD5/30，raw Theia4/10、2/30；warm参考10/10、17/30，仅为能力背景，不是跨结构单一loss因果比较。均为一个seed、已暴露Long三视觉类别开发子集，不是完整Plus或未见final。发布C0见过libero_all，后训练仅clean LIBERO10。

保持先前锁定的两组50k预算与评测清单，不依这次OOD再调参。另一个raw基线50k已实际RUNNING；Theia和motion固定训练继续。新增CPU7098883只查看既有clean录像，尚未声称实际视觉机制。

[完整20k报告](/path/to/Conv_AI/alignment/v39/completed20k_review.md) · [五模型匹配结果](/path/to/Conv_AI/alignment/paired_head_comparison_20261115/findings.md) · [统计解释](/path/to/Conv_AI/alignment/paired_head_comparison_20261115/interpretation.md)。

---

# 最新：固定开发评测已记录77/80条，存储未来占用核算完成

UTC：2026-11-16T00:59:33.506771+00:00。只读取完成数量，未根据部分成功率改配置或挑案例；全部完成及证据核验后由已锁CPU7097817汇总配对比较。50k匹配训练及motion20k继续，不重复已完成rollout。

CPU7098146已完成314秒：共享目录实测342.186GB；枚举尚需35,608个逐帧/视角教师缓存，结合全部在途endpoint、五条管线同时临时保存和5GB视频/结果预留，总预测390.952GB/400GB。预测是有假设的资源安排，不是未来峰值实测。保留当前固定计划，暂不额外下载模型或启动新大缓存实验；不删除旧结果。

[存储核算全文](/path/to/Conv_AI/alignment/storage_forecast_20261116/findings.md)。

---

# 最新补充：深度误差分解完成，固定闭环仍在执行

CPU7097905完成94秒，全部120行和原始基线复现。背景/光照/传感器的深度误差中，对比度项占65.59%/63.55%/51.53%；共同标准化可减轻差异，但剩余误差仍高于正常短时变化，没有策略收益证据，未新增深度训练。固定80动作头开发评测4/8分片完成，其余4个调度器确认运行；预锁定配对统计CPU7097817等待全部收集完成。原50k及motion20k训练继续，未改配置或案例。

[完整CPU分析](/path/to/Conv_AI/alignment/v48/affine_cpu_v1/findings.md) · [完成证据](/path/to/Conv_AI/alignment/v48/affine_cpu_v1/completed.json)。

---

# 最新进展：40k已核验，深度诊断完成，匹配评测仍在运行

更新时间UTC：2026-11-16T00:31:52.822483+00:00。

原三种clean-only方法已经各完成20k及140条开发评测；无对齐OOD68/120，普通Theia62/120，关系蒸馏65/120，跨视角62/120，时间阶段70/120（净+2、任务配对区间跨零，clean少1/20）。尚无稳定收益证据。不是完整LIBERO-Plus或未见final。

无对齐随机动作头40k GPU与独立CPU均完成：142窗FM0.073274622，自身30k→40k低16.054%，308训练episodes/31,648不同窗口。匹配Theia30k及动作可见P两组30k实际运行；双方50k尚未完成。固定预算及案例不因旧开发结果改变。

动作可见P的两组20k已完成；固定80开发评测控制器快照已有3/8个十案例分片完成，其余运行，暂不报整体成功率。CPU观察后继7097080已排依赖，避免原观察作业到时中断收集；不重复GPU评测。

显式DA3相对深度诊断完成30对/120行、70组去重双帧。首输入重复误差0，粗几何形状保留但背景仍改变深度，腕部及传感器检索较弱；全部十张背景面板已AI查看，无人工审阅/深度真值。成功GPU288秒，加保留的失败154秒共442秒。没有策略训练、没有新闭环，现证据不准入深度训练。

共享目录最新完整扫描为341.27GB/400GB（2026-11-16T00:27:15.337894+00:00），这是已测占用而非未来峰值保证；现有保存点继续检查整个共享目录。训练仅clean LIBERO-10，308/71 episodes独立划分；发布C0见过libero_all。OOD诊断缓存不进入训练。

[三方法真实结果](/path/to/Conv_AI/alignment/THREE_CLEAN_ALIGNMENT_RESULTS.md) · [40k阶段报告](/path/to/Conv_AI/alignment/v42/duration40000_findings.md) · [深度完整诊断](/path/to/Conv_AI/alignment/v48/findings.md)。


---

# Clean-only视觉对齐：当前执行结果

三种方法已各完成20,000动作更新和140个固定开发案例。数据均为clean LIBERO-10：308训练episodes、71独立验证episodes；发布C0曾见过libero_all。未将Plus图像、扰动算子或测试状态加入训练。

| 设置 | Clean | OOD合计 |
|---|---:|---:|
| 无对齐匹配基线 |20/20 (100.0%)|68/120 (56.7%)|
| 普通Theia patch对齐 |20/20 (100.0%)|62/120 (51.7%)|
| 关系蒸馏 |19/20 (95.0%)|65/120 (54.2%)|
| 跨视角软对应 |20/20 (100.0%)|62/120 (51.7%)|
| 跨示范时间阶段对齐 |19/20 (95.0%)|70/120 (58.3%)|

三条方法分别在普通Theia监督上独立加入patch关系、相机语义对应、跨示范阶段匹配。不是连续叠加训练。时间阶段相对无对齐净多2/120，但7个新增成功伴随5个新增失败、clean少1/20，任务配对bootstrap区间跨0，尚无稳定收益。

这是一个训练seed的LIBERO-10/Long对应LIBERO-Plus旧开发子集，覆盖光照、背景纹理、传感器三类；不是完整LIBERO-Plus或未见final。各类结果和逐案例来源见[已有结果入口](THREE_CLEAN_ALIGNMENT_RESULTS.md)。

后续独立实验正在检查完整随机多层动作头的训练充分性，以及保留对齐通道是否有帮助。已锁定的Theia20k前10个开发rollout正常完成，剩余30个按同一清单继续；动作可见通道两组已写出20,000次更新，但最终GPU恢复探针/CPU独立核验尚未全部完成，因此不报该轮成功率。长程50k实验和clean运动区域加权20k实验仍在运行，不把排队或中间loss当成OOD提升。

完整Long的2519个官方变体及500个clean参考案例已做CPU清单核对，没有启动该全量评测。修正了清单两个汇总计数，原始文件保留；所有逐案例定义均不变。参见[清单与边界](evaluation_reservation_20261115/README.md)。

共享目录最近完整扫描：2026-11-15T22:18:59.905297+00:00，326,862,300,672字节（326.86 GB），上限400,000,000,000字节。后续保存继续执行全目录容量检查；不删除旧模型和结果。

追加更新：动作可见P两组20k现已完成全部核验，同142窗Theia动作FM比同结构基线低6.977%，但80条闭环开发尚未完成，不能称OOD收益。已依据clean后期曲线准入两组等预算50k，CPU预检完成、两组恢复资格GPU运行，详见[v46](v46/README.md)。固定空间去均值的CPU诊断没有改善cosine，未启动该路线策略训练。

最新闭环已完成：完整随机raw-memory动作头20k的Theia clean4/10、OOD2/30，匹配无对齐5/10、5/30；背景两组0/10。这是新的负结果，不能与另一动作可见P的验证loss优势混淆。官方与独立计数完全一致；全10背景固定帧AI审阅已完成，原CPU图表字段错误独立修复、没有重跑评测。[完整结果](v38/completed20k_review.md)。
