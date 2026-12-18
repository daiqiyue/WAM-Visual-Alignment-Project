v23是项目自定义的Memory一致性消融，不是S-VAM、Robust-WAM或AGRA原论文复现。原方法历史结论与代码保留于v3/v4/v5及之后各独立轮次。

对照：v21背景增强无对齐、v21均匀Memory、v22全局动作梯度加权Memory，全部只读的独立C0、seed0、5,000更新模型。v23仍独立C0，不继承任何对照或smoke参数。

唯一改变：全局784token的权重归一化改为两个latent时间各392token分别归一化。相机划分、视频层0/4/8/12/15/19/23/27、共享raw第17层、reader结构、336张量与原动作读取点均保持。M_i=F17+A_i(F_layer_i)，每个零初始化reader使共同C0函数与原native单F17读取一致。

教师仍为本模型停止梯度clean actor memory；不是DINO、Theia、真实未来或新语义／几何标签。所有真未来仍仅用于原视频loss。权重是clean动作loss的VJP，不是注意力或物体标签。执行没有权重或教师。辅助梯度必须实际进入video LoRA／reader，不能只训练丢弃头。

冻结数据顺序、原动作与视频目标、lambda0.1／LR1e-5／clip1和native执行协议。CPU数学资格→真实global16精确回归→独立C0 balanced16与恢复→CPU实际终审／审阅→固定独立C0 5,000→严格40开发对照。每一步实际状态分开记录；失败不改旧证据。

补充实际只读诊断：固定20训练窗口检查C0／v21Aug／v21均匀／v22及完成后的v23。比较实际动作读取memory和video LoRA／readers参数梯度，含原视频FM主目标。零optimizer更新、零rollout；所有公式／指标预先固定，不是新的策略训练或对原方法贡献。梯度方向不直接等于控制收益，当前v23不改参。协议 /path/to/Conv_AI/alignment/v23/diagnostics/gradient_contract/plan.json。

只读历史诊断实际完成并终审：共享表示梯度多数近正交；辅助／主任务比例在video LoRA和reader差别大。action LoRA直接aux梯度0是Memory结构，head仍受动作FM训练，不是漏训。时间均衡会同时改变权重模式和实际梯度强度，不能把未来分配单独当作机制因果。证据 /path/to/Conv_AI/alignment/v23/diagnostics/gradient_contract/historical_findings.md。无新训练或rollout。

后验CPU派生实际完成：在每个窗口内拼接八memory的梯度，再汇总时间／视角平方范数，8层未当8独立示范。名义future权重与真实memory出口梯度能量不同；不是共享F17／参数更新、未来信息或控制贡献。全公式／模型／窗口保留。证据 /path/to/Conv_AI/alignment/v23/diagnostics/gradient_contract/memory_energy/historical_findings.md；不改变原v23接口或训练。

3,500步实际阶段：所有机制保持，固定20验证中clean／optical／background FM分别比均匀Memory高0.1453%／0.7922%／0.8632%，不作控制收益结论。CPU6930915六个原始点与3,541训练点三图已AI查看；前3500输入前缀匹配、episode隔离通过。原GPU6928491继续固定5000，未选中间checkpoint、未修改方法。

最终5,000训练实际完成并恢复终审：GPU6928491／7930秒、CPU6928492／97秒。机制未变，完整前缀／权重检查通过；七验证点与5000raw点三图已AI查看。当前没有离线优势，不能把新闭环排队／运行当收益。已自动提交4组40开发闭环及142验证，无新策略续训；最终checkpoint d5a4d4f24d83f5f9a30a7990cdba8259c754177372b921fbe0cc4609cfc383c9固定。

新v23最终checkpoint的只读诊断已实际终审：GPU6929479／317秒、CPU6929480／16秒，20固定train窗口，零更新／零rollout。参数图CPU6929773／16秒、后验memory能量CPU6930099／12秒，三图全部实际AI查看。背景shared aux/main norm10.55%、光学3.56%，方向近正交／轻度负相关；不支持严重梯度冲突为既定主因。future名义50%对应memory辅助平方梯度约6.67%／5.01%，不是未来信息或控制贡献。所有公式／模型保留，未据此修改参数。完整解释：[combined_findings](/path/to/Conv_AI/alignment/v23/diagnostics/gradient_contract/combined_findings.md)。历史及新只读诊断合计868 GPU秒，与策略训练／闭环成本分列。

v23全证据已完成：40新／80复用有效开发trial，clean9/10、OOD18/30；相对均匀10/10／23/30没有OOD新增成功、5新增失败，clean006另失败。两项预先priority均失败，当前配置不续训／扩seed。142验证313旧scalar精确复现、完整梯度与全部40稀疏抽帧均实际AI查看。GPU总11803秒／3.2786h，旧参考不重计。闭环／验证／诊断／抽帧与修图的真实完成见completed_findings.md；无新方法收益结论。整体目标active，下一步仅先检查clean-aug动作输出一致性接口；尚未新训。
