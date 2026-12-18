# 5000步实际状态补充

三个同结构原生784分支已全部GPU/CPU核验；原动作主体仍冻结、仅LoRA+bridge。teacher/readout只入loss，当前未来位置仍均存在；不是完整重训head。辅助拟合非常弱，尚无clean/OOD结果，不把接口恢复或loss微降算作alignment收益。[阶段证据](round_5000_review.md)。下方保留完整机制及历史。

---

# 三组首2500全部核验完成；梯度诊断完成（UTC 2026-11-18T11:45:51.426166+00:00）

| 分支 | 2500步固定142窗动作FM | 自身辅助loss | 辅助相对起点 |
|---|---:|---:|---:|
| none | 0.00430658 | 0.00000000 | — |
| current | 0.00431337 | 0.59135205 | -0.0215% |
| future | 0.00431921 | 0.49515780 | -0.0249% |

三组动作验证基本持平；辅助目标不同不能跨分支按绝对值排名，当前没有明显目标拟合进展，不能声明收敛。全部308训练episodes/2477不同窗口；336个FP32张量、optimizer/RNG/下一更新恢复精确，teacher/readout移除后的物理动作一致，GPU及独立CPU均通过。三方法独立C0，后续各自恢复自己的2500状态，不串接彼此。

v74实际H200 GPU7156952 completed0:0/576秒，CPU7156993 completed0:0，固定4个clean训练窗口、3状态12次梯度测量。加权对齐/(动作+视频)共享梯度范数中位数：C0约5.64%、current1000约5.40%、future1000约5.43%；video/align cosine约−0.02。梯度存在，未支持严重梯度对抗解释；原始范数不等于AdamW实际参数步长，不能据4窗口认定loss平坦根因或OOD收益。[完整梯度证据](../v74_gradient_balance/findings.md)。

原预算下一阶段5000作业none7157287/current7157236/future7157180已实际提交；未来组已RUNNING，其余状态见first2500_completed.json。依首段最长5075秒，待跑两组预留按1.25×实测+600秒=6943.75秒调整到2h；已运行future保留3h。没有减少2500续段/总20k更新、重启GPU或修改原科学source；其他阶段保持较宽3h预留待实测。[具体操作](resource_5000_observed_walltime_v6.json)。

获准coc-ice/coc-gpu的L40S额外池仅用于独立只读v75 GPU7157446。固定C0及三组2500，4个旧clean训练窗口；记录真实BF16加法与FP32参考、各时间/相机/reader变化及同权重base_only动作敏感性。base_only保留原生当前与future-noise位置，不能称无未来；不改融合gain/归一化/精度，不缓存全数据hidden states，不产生训练更新或闭环。它是新GPU推理兼容/局部精度检查，非H100控制结果。[预锁方案](../v75_memory_precision/plan.json)。

新clean/OOD计分仍0，均unavailable；固定420已暴露开发案例仅在三组20k严格核验后运行。全局OOD接近clean目标未达到。C0见过libero_all；后训练仅clean LIBERO10，旧v3/v4/3278正式结果不改。以下保留历史。

---

# 训练机制补充（UTC 2026-11-18T10:33:32.995291+00:00）

三组完整142窗1000步验证均已实际完成，动作FM基本持平、辅助验证变化不到0.01%，不能据非零梯度就声称目标已学会/训练充分。λ仍只按action共享梯度校准；v74将补测video梯度与各目标夹角，当前GPU7156952为RUNNING，结果未出，不预认定原因，不改当前方法/训练设置。[真实验证](matched1000_validation.json)。以下保留历史。

---

# 三组共同C0和主训练首16步已核验（UTC 2026-11-18T09:45:19.963761+00:00）

none2500已GPU/CPU完成，current/future主训练分别已有164/130个真实更新。三组独立C0的native memory/归一化动作一致性通过，完整142窗初始actionFM均0.0043386125830116905；首16个真实更新的样本、action/representation/video loss、gradnorm、λ均精确复现各自资格。全部8个实际action memory有动作梯度，对齐组辅助loss对全部8路和videoLoRA的梯度非零；GTfuture不进condition，teacher不改变RNG。[CPU核验入口](main_starts_verified.json)。

当前/未来初始辅助loss分别0.591479/0.495281，因目标不同，不能横向按loss高低排方法。初始共同真时间教师读出指标逐项一致=True。只是准入和早期训练，不说明训练充分或OOD提升。

两组原GPU7155018/7155065继续运行，首段2500、完整20k、无32-token续训。时间预留3h只改资源，不改模型/数据/权重；科学源码保持原SHA。0新增计分rollout，新clean/OOD成功率为空。以下保留历史。

---

# 状态补充（UTC 2026-11-18T09:18:34.713897+00:00）

原机制不改。none实际2500更新、GPU保存恢复/teacher-free动作一致通过，独立CPU核验已完成；current/future主训练尚未开始。没有重新设计动作头、增加32token训练或新增OOD数据。以下保留历史。

---

# 主训练与评测资源的实际边界

none主训练已实际执行，current/future主训练仍排队。三者保持相同C0/native784/8reader与原actionLoRA，首16主更新精确复现同组资格；H200训练不依赖在线物理仿真。闭环固定使用与旧精确物理参考匹配的H100/8462Y+CPU，所有新分支共用此评测硬件；这是执行环境一致性选择，不是方法贡献。原精度、归一化、mask、位置、状态与RNG检查未降低。

---

# 实际准入及本轮对照

全8路实际action memory的梯度/无教师执行/恢复已验证；teacher为冻结V-JEPA2，固定readout权重来自512个clean训练窗的当前+近未来共同拟合。所有分支共用这个固定坐标；current指本轮对齐SGD对T0/T1都用当前标签，不表示该readout历史拟合没有未来标签。比较的是同一公共readout下额外未来监督的效果，必须同时看none控制。

本方法为本项目的固定教师读出适配，不称原ARPS/AGRA完整复现。native784和零初始化8路残差保持，原action DiT仅LoRA，真实未来只能进loss；推理删除教师/readout。三组已各16真实更新和CPU恢复，主20k三组独立C0已提交，未有主闭环收益。

---

保留native784多层残差memory，动作实际读8层reader；固定的loss-only语义读出头从同一memory预测冻结V-JEPA2当前/近未来字段。核心新变量是固定语义坐标锚定，防止可训练辅助头独自吸收监督误差；不是改变动作头架构。

none/current/future共享所有策略参数及初始化。current与future只改T1目标；T0、mask、教师、层、空间ROI、loss和权重相同。读出头已有clean训练拟合，固定且推理删除。必须实测梯度、native初始行为和恢复；通过并不表示控制收益。
