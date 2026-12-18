# 冻结V-JEPA2：真实保存起点的视觉扰动诊断

CPU7169428、GPU7169429、独立CPU7169430及原始/标准化对照CPU7169516均COMPLETED0:0。实际编码140起点×两视角=280个静态clip；120个OOD起点全部与对应clean物理状态、proprio、instruction精确匹配。没有新策略训练、checkpoint、渲染或rollout，不读取成功/失败选样本。

## 主要结果

教师不是对视觉变化完全不敏感。以下是原训练统计标准化后的patch cosine中位数，每格40个已暴露开发案例，来自十个任务；不是40个独立训练示范。

| 扰动 | 外部视角 | 腕部视角 |
|---|---:|---:|
| Light Conditions | 0.8520 | 0.8653 |
| Background Textures | 0.7458 | 0.6634 |
| Sensor Noise | 0.6285 | 1.0000 |

传感器腕部有24/40原始RGB逐字节相同，因此该格中位数1不能称教师抗噪能力。仅16个实际变化输入的次要、事后拆分：patch cosine中位数0.916109、pooled cosine 0.994960。完整240行保留，不以该拆分替代全体结果。

背景下全局mean-pooled cosine中位数为外部0.8585、腕部0.7467；空间关系KL中位数为0.01465、0.02019。不同读出反映不同敏感性，不能只凭高global cosine断言任务相关特征没丢失，也不能将该空间自关系KL与学生跨时间KL直接按比例比较。

## 原始与train-only标准化读出

固定同一份FP32教师输出，额外CPU计划在尚未查看教师指标时记录，原执行已经开始且原CPU回执已存在；不是原计划的一部分。两种读出、所有案例与视角均保留。标准化结果逐案例重算与原CPU实际最大误差0，预设CPU容差也另有记录。

原始背景patch cosine中位数0.8917/0.8401，标准化后0.7458/0.6634；但不能据此认定标准化是bug。全局偏置、均值去除和通道加权本来会改变cosine的意义。

相对各自同任务clean初始化7/8的特征变化，背景MSE比值中位数由1.935/1.243变为1.740/1.145，反而变小；居中空间关系KL比值由1.175/0.630变为1.323/0.789，方向不同。原始与标准化绝对MSE单位不同，不横比。该clean参照有物理状态差别，也不是因果或相同状态的无扰动基线。

所以本次不支持简单将训练统计标准化定为主要故障，也不据此自动删标准化、更换教师或修改当前训练。

## 能回答和不能回答的事

可以确认现有教师在该批保存起点上对背景和外部传感器变化敏感；也能区分未受扰动输入与表征保持稳定。不能把教师敏感直接等同于策略失败原因、信息丢失或OOD性能上限。

每clip重复同一张已保存RGB四次，沿用官方resize292/crop256及8×8池化；不是训练实际4帧历史、近未来clip或整条闭环轨迹。物理state相同也不独立证明相机外参/全部XML物理属性相同。结果仅用于已暴露LIBERO10/Long开发诊断，不是完整Plus或未见final。发布C0见过libero_all，策略后训练仍只用clean LIBERO10；本项没有将OOD数据用于任何模型/统计拟合。

## 实际成本和下一步决定

GPU7169429分配165秒=0.04583 H100小时，包含导入、加载、IO，实际教师编码/池化22.642秒，峰值torch分配约1.31GB。只有特征/小指标新增到Shared；容量准入394.621GB+原主训练/评测及本诊断3.222GB预留=397.843GB<400GB，全部旧结果保留。

下一步继续完成已在运行的current/future固定5000，先严格部署和60clean，再审阅是否执行原锁定360 OOD开发rollout。没有因为诊断结果继续加步数、换教师、扫loss或另起新策略。整体OOD接近clean目标仍未达成。

[全部配对指标](/path/to/shared/assets/cosmos_visual_alignment/v102_teacher_visual_shift/paired_visual_shift.csv) · [像素是否实际变化](/path/to/shared/assets/cosmos_visual_alignment/v102_teacher_visual_shift/input_pixel_identity.csv) · [同特征两种读出](/path/to/shared/assets/cosmos_visual_alignment/v102_teacher_visual_shift/raw_vs_standardized/per_case.csv) · [原始/标准化全部摘要](/path/to/shared/assets/cosmos_visual_alignment/v102_teacher_visual_shift/raw_vs_standardized/summary.csv) · [完成证据](completed.json) · [实际分配费用](actual_completed_accounting.json)。
