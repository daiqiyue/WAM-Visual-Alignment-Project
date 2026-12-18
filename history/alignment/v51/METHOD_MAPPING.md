UTC 2026-11-16T15:16:17.012375+00:00：20k GPU/CPU completed；首评测前锁名数字错误failed190s/0动作，局部CPU回归passed，修复首批GPU7114921与controller7114922已提交。

---

# 方法映射

本分支为本项目的教师替换实验，不称原论文完整复现。学生直接复用v50/旧warm-native H17结构；DINOv3 final densepatch768，去CLS和4registers，14×14，独立两相机，RGB offsets0/+2，原视频/动作时间映射保持。预处理由Theia原processor变为DINO对应的全帧area224/ImageNet，故不是只改模型权重的纯因素。

视频表示的对齐梯度由v50实际检查可到达动作读取的videoLoRA；辅助教师只进loss。执行严格恢复全部340参数后删除projector，完全不构造教师。严格恢复时仅将inference_teacher_present元数据False规范回历史训练值None；真实teacherNone断言保留，其他初始化和source identity逐项相等。该问题在新部署代码运行前处理，不声称旧实验有错误或收益。

从资格20窗扩至142窗时，错任务参照不能继续固定偏移2（可能仍是同任务）；改为第一个循环不同任务。此参照只做读出，不改变训练loss/动作输入；CPU固定验证142索引全部不同任务。资格旧实现及结果不改。

普通Theia、无对齐20k的旧匹配结果复用，新增DINO20k固定140开发评测。Teacher、必要预处理及训练在线编码成本是差异；不能把自监督loss下降当作OOD收益。

最新5k阶段已GPU/独立CPU完成：308 clean训练episodes/4877不同窗口、142固定验证窗。当前/未来×两视角读出及重复当前教师参照已保留在duration5000_review.json；对齐目标拟合改善但没有本分支新OOD控制成绩，不能跨教师loss排名。
