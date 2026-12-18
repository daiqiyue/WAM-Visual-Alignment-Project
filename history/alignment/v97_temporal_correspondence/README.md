## 当前：零更新可行性已完成；后续独立资格已提交

CPU7168441/GPU7168445/CPU7168446均COMPLETED0:0；40固定clean窗口通过真实目标/梯度与独立CPU核验，权重未变，0新rollout。验证重复当前参照明显优于原生未来关系，故新增匹配current-relation对照。v98仅提交三组16资格，尚无完成训练或控制收益。[实际结果](findings.md) · [下一步独立资格](../v98_native_relation_qualification/README.md)。

# v97：原生视频表示的跨时间空间对应蒸馏

这是完成32-token接口诊断后的独立候选，不续训旧失败模型。当前只做可行性，不启动训练或新增闭环评测。代码和小型日志在personal scratch；矩阵和固定图例在Shared，新增预留300MB，总盘不得超过400GB。

## 假设与明确差异

v94已证明保留原生784路径可恢复clean；未来预测额外支路被读取，但只带来不确定的小幅OOD差异。本候选直接监督动作原本读取的H17 current/future视频token之间的空间关系，避免把学习任务完全留给可被丢弃的projector或较弱额外分支。它不保证改善控制，先验证目标及真实梯度。

冻结现有V-JEPA2，沿用真实四帧因果clip、train-only通道统计，current和近未来[2,4,6,8]各端点平均得到8×8两相机目标。对每个相机分别将current与future场减去空间均值、单位化，构造64×64余弦矩阵，按行/列双向KL，温度0.1。教师只进入loss。学生取原生H17两时间组，包含当前观察和未来噪声，不能使用GT future前向作动作输入。

原生网格为[time2,row14,view2,column14]。教师resize292/center-crop256；学生在u=(18+256*(i+.5)/8)/292处做固定可微双线性重采样，保证名义网格中心对应。它不能保证VAE和教师感受野完全相同。采用矩阵实现，使CUDA backward遵守现有确定性限制，不使用不确定性grid_sample backward。

原生784输入、八个零初始化多层残差、原生动作DiT/QV LoRA、视频LoRA、位置/归一化/采样均保留。没有新动作头、32-token替换、attention bias、真实未来输入、动作创新量W、Plus训练图像或扰动增强。

这不同于已完成的v33 Theia当前patch关系MSE（该轮没有OOD收益），也不是ARPS或DC-WAM的完整复现。原文ARPS启发采用视频教师未来目标；DC-WAM启发关注动态，其action-query routing消融退化，故本轮不直接改动作query注意力。

原文：[ARPS](https://arxiv.org/html/2609.23369v1)、[DC-WAM](https://arxiv.org/html/2607.25918)。这些来源只支持设计动机，不证明本Cosmos改编的效果。

## 预先固定的测量

每个split按现有Windows顺序选择每任务前两个near-valid窗口，共20train+20validation；不会根据生成质量、loss或成功结局挑选。episode独立性按实际episode数单列，同episode的两个阶段不算两个示范。

全部保存native关系、重复学生当前、教师真实跨时间、重复教师当前四组小矩阵及逐相机KL、熵和打乱空间标签参照。只存小矩阵，不存全量多层hidden。20train窗口测动作/辅助H17梯度、两时间梯度及方向；其中前两个固定索引再测video LoRA真实梯度及固定seed动作在计算教师/目标前后不变。模型权重最终哈希必须不变。独立CPU重算全部40窗口KL并核查原始关系矩阵和来源。

这些是目标/梯度可行性，不是学习、收敛、控制改善或新OOD成绩。若通过，仍需根据目标质量与梯度实际证据锁定独立单因素训练方案；本阶段不自动提交主训练。

[源码与坐标](objective.py) · [锁定方案](plan.json) · [真实作业](jobs.json) · [CPU测试](CPU_completed.json) · [最终独立CPU回执](completed.json)。尚不存在的回执表示尚未完成。
