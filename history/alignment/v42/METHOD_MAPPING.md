50k匹配两组已真实终审及80闭环完成；action确实读取多层表示、教师仅loss、推理移除仅监督projector。OOD对齐4/30低于匹配8/30，因此修通表示读取本身并未带来该配置控制收益。[结果](completed_evaluation_findings.md)。

本次执行恢复不更改训练、动作协议、checkpoint或案例；原0动作中断保留，恢复同案例/随机数/严格起点hash，不把基础设施错误算策略失败。具体根因仍未知。[执行证据](recovery_startguard_20261116_v1/README.md)。

最新匹配40k只读结果：两组架构、初始随机动作头/bridge、clean采样与预算一致；Theia辅助目标拟合改善没有保持30k动作FM优势。层H8、原训练loss和推理结构不变；不修改已锁50k协议，不把验证FM替代闭环成功率。详见matched40000_findings.md。

---

# Baseline50k完整核验及真实学习曲线完成

GPU7085908/CPU7085909均COMPLETED0:0；该最后10k段15296GPU秒，独立CPU117秒。308episodes/37440不同窗口，完整optimizer/RNG/参数恢复和原生采样通过。固定142窗FM0.071195，较40k−2.838%，39/71episode较低32较高，探索性配对区间跨0；不是控制收益。Theia50k未完成，暂不跨预算比较，无新50krollout。曲线CPU120秒并实际AI查看，所有30000训练点/13验证点保留。

[完整50k结果](baseline50000_findings.md) · [真实曲线](learning_baseline50000_v1/results/curves.png)。

---

40k追加事实：仅训练时长变化，原结构/目标/LR不变；无对齐40k核验完成，50k未完成。阶段loss进展与控制收益分开，见duration40000_findings.md。

---

Theia长程准入更新：独立原20k继续，full随机167M actionhead/bridge与rank8videoLoRA、H8 Theia0.1及LR均不变。仅预算延长50k及保存/验证每2500；不使用额外16恢复步作为main起点。matched20k FM高于对照7.245%，末1k反弹，未当作alignment收益。[决定](full_head_theia_admission_findings.md)。

# 方法映射

固定已有完整随机原生action DiT/bridge，共167287560可训练参数，读取Cosmos深度[0,4,8,12,15,19,23,27]。两组初始actor/bridge SHA为3f7710c785dcf2edbc70d0bd263a1cbd935d31d52ea53db1e93595c584ea2d9a。视频C0和rank8 LoRA保持，head LR1e-4、其他1e-5、batch1/accum1、原生4步采样/8动作重规划。

无对齐继续动作/视频FM，Theia另加冻结CDiV H8 patch cosine0.1；只比较等预算的独立分支。当前/future latent、两相机、归一化与PE保持。RGB+2目标仍是[2,4,6,8]压缩组的代表，非密集未来对齐。监督projector/teacher推理移除；v39的动作输入P则必须保留，两者不混称。

v42仅改变训练时长及不消耗随机数的保存/验证频率。execution_v2仅修复arm/mode目录与证据归档，未改模型/目标。实际GPU资格计算可在CPU核验后复用；原FAILED作业不改写为成功。
