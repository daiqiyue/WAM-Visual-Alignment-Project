# 新独立预测读取：三组固定5000训练完成

独立CPU7164004完成全部六个checkpoint的压缩/解压SHA、来源、共同初始化和数据覆盖核验；不是只靠Slurm绿色。三个最终恢复点均保留完整FP32 AdamW/RNG，并有同Runtime参数/optimizer/RNG/物理动作读回通过。16步资格另有真实冷重建和下一步恢复证明；部署的5000冷加载正在评测启动流程中，未提前称完成。

| 模型 | 初始动作FM | 5000动作FM | 自身aux初始→5000 | H100分配小时 |
|---|---:|---:|---:|---:|
| none | 0.004338924 | 0.004306004 | 0.000000→0.000000 | 1.9914 |
| current | 0.004338924 | 0.004289339 | 2.964490→1.625800 | 3.0658 |
| future | 0.004338924 | 0.004304935 | 2.663460→1.851044 | 2.3350 |

同142窗口/71独立clean validation episodes；三组各5000更新、308train episodes/4877不同训练窗口。四个FM噪声重复不是四个示范。current两个头监督当前教师；future监督未来绝对和变化目标，因此不能按aux数值大小给方法排名。实际aux是SmoothL1(beta1)+1−cos的组合，MSE是另外的诊断。

动作验证基本维持C0水平，不能据此宣布clean100%或OOD收益。未来绝对读出相对零state输入MSE改善4.5%–7.3%，但delta MSE未胜零变化；零state会改变分布，不能单独证明跨样本信息，delta方向cosine未单独存储。先看闭环控制，不自动续训。

三项训练合计7.3922 H100分配小时，包含staging、取数、验证、容量扫描及保存，不是纯更新时长；none/current在node010-20，future在node010-30，不能把硬件/IO差别全归因于目标。CPU绘图不新增GPU计算。

所有原始训练标量保留；图中训练线为100步描述均值，原始散点可见。完整142验证与short20验证分别绘制，不插值成测量；只连接实际记录点。

[验证图](/path/to/shared/assets/cosmos_visual_alignment/v94_parallel_predictive_evaluation/learning_all5000/validation.png) · [训练图](/path/to/shared/assets/cosmos_visual_alignment/v94_parallel_predictive_evaluation/learning_all5000/training.png) · [未来读出诊断](/path/to/shared/assets/cosmos_visual_alignment/v94_parallel_predictive_evaluation/learning_all5000/future_readouts.png) · [全部来源SHA及图片/PDF](completed.json)。

Shared容量准入实测397,051,189,248B，新增评测和日志预留2,150,000,000B后仍小于400,000,000,000B。clean GPU7164499/7164500/7164501已启动，当前仅startup，不称60例已完成；OOD未提交，0新增已计分rollout。

C0发布模型见过libero_all，后训练仅clean LIBERO10。无Plus图像/环境进入训练，无扰动增强或创新量W。当前是保留原native784+独立32状态读取的自有改编，不是原ARPS强制bottleneck完整复现，也不是从头训练完整action head。
