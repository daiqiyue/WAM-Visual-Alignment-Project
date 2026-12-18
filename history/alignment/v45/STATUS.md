完整140开发评测已完成：clean20/20；light34/40、background13/40、sensor19/40，OOD66/120。相比无对齐68/120净−2、普通Theia62/120净+4，未证明整体收益，不追加此分支步数。[全部真实结果](completed_evaluation_findings.md)。

---

最新评测进展：首20条GPU7105303已COMPLETED0:0，其余120条7106623–7106628已按锁定协议全部提交；没有按成功率筛选。完整140成绩尚不可用。

---

# 最新：运动区域加权20k完整完成，固定140开发评测运行中

主训练GPU7092966及独立CPU7092967完成；308 clean训练episodes、17788不同窗口，71独立验证episodes/142窗。checkpoint SHA993d2c0a88afb321abda3b1dce7a3c70b5e845062b89d926e8b6ec52aa674b47。完整参数、optimizer/RNG、下一更新和无教师原生采样检查通过。四个5k主训练段合计8.4483分配GPU小时，不含资格和旧共享教师生成成本。

固定20k验证动作FM 0.004338577968；比无对齐高1.052%，均匀Theia教师损失比普通Theia高3.622%，没有拟合优势。CPU只读核对v1因日志路径误指物理checkpoint目录而失败，v2修正逻辑JSON路径后CPU7105682完成，原错误保留，没有重训或重跑策略。

第一组固定20条GPU7105303实际运行，读到18/20条；尚无完整140条汇总。其余120条由原执行器在基础设施契约检查后提交，不按第一组成功率决定。已读取的局部结果不用于选案例、模型或改变后继协议。不能称完整LIBERO-Plus或未见测试。

[实际20k配对验证](review20000_v2/findings.md) · [主20k完整恢复](main_endpoint_20000_verified.json) · [固定评测协议](evaluation_plan.json) · [实时评测作业](evaluation_jobs.json)。

---

# 15k核验与匹配验证完成；固定20k训练正在运行

GPU7092964/CPU7092965完成8115/19秒，308episodes、13749不同窗口；独立CPU7102521完成全部142窗和71episode配对。动作FM相对普通Theia−0.1378%，34episode较低/37较高；统一教师loss+3.8466%，不当作控制收益。GPU7092966继续20k，140条开发评测尚未运行。

[15k真实结果及证据限制](review15000_v1/findings.md)。旧结果与冻结源码不变。

---

# 最新：运动加权10k已完成，真实训练/验证曲线已查看

GPU7092962完成7474秒、独立CPU7092963完成113秒；308训练episodes/9452不同窗口。相同142窗：无对齐动作FM0.004303638、普通Theia0.004328147、motion0.004312025。motion相对普通Theia低0.3725%，45/71验证episodes较低、26较高；共同均匀教师读出loss反而高4.147%。尚无motion本轮OOD成绩。

全部340张量、optimizer/RNG/下一更新和原生无标签/权重推理检查通过。CPU7099381完成三组30,000个已提交训练点和全部可比验证曲线，并已实际AI查看；训练均值微降，动作验证没有一致后期改善，教师读出仍改善。自身5k→10k动作验证+0.302%，教师读出-16.978%。缺失的早期142窗点不插值，20窗不混入。

15k训练7092964已实际运行，固定20k/140开发案例不变；其他两组50k匹配训练继续。原20k P两组80条开发结果和负结论保留，不将这条warm-native motion分支与P分支混称。

[最新10k统计](/path/to/Conv_AI/alignment/v45/review10000_v2/findings.md) · [真实学习曲线](/path/to/Conv_AI/alignment/v45/learning10000_v1/results/curves.png) · [曲线说明与全部原始点](/path/to/Conv_AI/alignment/v45/learning10000_v1/findings.md)。

---

# 最新：运动加权10k完成并核验，15k已运行

GPU7092962 COMPLETED0:0/7474秒，CPU7092963 COMPLETED0:0/113秒，308训练episodes/9452不同窗口。相同142验证窗动作FM：无对齐0.004303638、普通Theia0.004328147、motion0.004312025；motion比普通Theia低0.3725%，45/71验证episodes较低、26较高；共同均匀教师读出loss反而高4.147%。这不是OOD收益，尚无新闭环结果。

全部340张量、optimizer/RNG/下一更新、原生采样及标签/权重不进入推理的检查通过。独立CPU统计的编号类型错误已修正，原7099236失败记录保留；7099265完成，仅CPU重新统计。固定20k/140开发评测不变，GPU7092964实际15k续训运行。CPU7099381整理所有30,000个已提交训练点和真实验证曲线，尚未声称实际查看图表。

[10k匹配统计](review10000_v2/findings.md) · [独立完成证据](main_endpoint_10000_verified.json)。

---

# 最新：首5k完成并独立核验，动作拟合与均匀对照基本持平

308episodes/4877窗口、71验证episodes/142窗；340参数/optimizer/RNG/下一更新与无标签/权重推理通过。motion动作FM0.004299049，均匀Theia0.004302128（低0.0716%，41/71episodes较低、30较高），无对齐0.004297896。共同uniform teacher loss高4.843%，保留不利点，不能当作OOD收益。

原20k目标不变，10k7092962已RUNNING，新闭环未运行。[匹配5k](matched5000_findings.md) · [实际点](matched5000_review.json)。

以下保留历史快照。

---

主训练实际更新已确认：GPU7092960已写出至少133条完整optimizer更新，前16步逐项精确复现独立C0资格，已开始采样不同训练episodes，不是只加载模型。首5k/总20k尚未完成，0新闭环结果。[真实启动快照](main_started_actual.json)。

# 最新：资格/部署完成，20k全数据训练已准入并启动作业

两组16+512、独立CPU340张量/optimizer/RNG/next-update/无教师和mask推理均完成。资格曲线已AI实际查看，motion验证action相对均匀控制高0.232%、均匀teacher loss高1.811%，不能称优势。224个video LoRA张量16步差L2=0.00638746。

满足预锁最低正确性与拟合门槛，准入一次独立C0的20k full-data trial，不继承资格权重。首段GPU7092960已RUNNING（C0本地验证加载阶段）；后续10k/15k/20k依赖每段独立CPU审计，执行器7092968已运行。当前主训练未完成、0新闭环结果。

训练仅308 clean LIBERO10 episodes，71独立验证episodes/142窗；原教师/层/动作头/LoRA/LR/动作协议不变，只改外部loss空间权重。20k后固定140旧开发案例，对比复用280条同预算控制，不根据成功率选择案例/checkpoint。

[实际准入及不利证据](admission_findings.md) · [全部资格曲线](qualification_learning/curves.png) · [主训练协议](main_protocol.md) · [主作业](main_jobs.json) · [实时执行器](main_controller_status.json)。

以下保留历史。

---

主训练/评测实现已独立准备并锁定，CPU源/索引/案例检查通过；真实移除teacher/projector的部署检查完成。主训练仍未准入，待两组512完整恢复及曲线审阅。新执行源码不改写任何qual/旧模型。[20k固定协议](main_protocol.md) · [部署来源及范围](deployment_findings.md)。

部署GPU7092314已完成313秒：无教师/P推理、native↔Policy和direct↔IPC各自逐元素一致，使用两个独立clean current来源；counter/cache/RNG重置通过。[真实部署与范围](deployment_findings.md)。全数据CPU7092313核对308/71episodes、20k预计17788不同窗口、固定140开发案例及280控制来源通过。两组512仍在训，主20k未准入。

最新：两组16步GPU及独立CPU核验均已COMPLETED；340张量/optimizer/RNG/next-update/原生无教师与mask推理通过。GPU各591秒、CPU各117秒，完整资格见[16步报告](qualification16_findings.md)。512依赖已通过等待调度，20k/新闭环not run。

最新：两组各16真实更新已完成，均匀控制精确复现旧Theia前16条；motion的加权对齐H17梯度1.29891e-6、同初始action梯度8.17494e-5，数据权重未消耗RNG。checkpoint/原生推理资格仍在运行，不把16更新等同完整资格。512仅依赖资格通过；20k主训练/新闭环not run。[原始测量](milestone16_updates.json)。

# 已完成clean掩码检查及CPU索引/RNG检查；真实GPU资格已提交

CPU7091715完成119秒：20窗/20个clean训练episodes，两相机80张RGB，既有Theia缓存，无新编码。10张面板全部AI查看，不声称人类审阅或GT mask精度。CPU7091895完成11秒：明确时间/相机索引、腕部均匀/静态和无效未来回退、零RNG消耗通过。

两组独立C0：zero为原均匀Theia0.1控制（不是无alignment）；motion只改外部相机loss权重。各16更新、独立CPU恢复/采样核验后各512四窗口拟合已排依赖，GPU是否完成以实际输出为准。当前主20k/新闭环not run。

[全部mask审阅](mask_review.md) · [冻结训练资格方案](training_plan.json) · [实际作业](jobs.json)。400GB共享上限保留。
