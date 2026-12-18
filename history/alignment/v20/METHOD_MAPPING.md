validation71已继承原v14数据at/spec组装，实际CPU比较原20的当前/背景/未来RGB、proprio、动作、mask与state编码，逐项一致；仅新122调用原官方强制光学函数，5family重复精确、改未来RGB/actions四案例结果不变。该输入通过不能代替原20模型标量复现；GPU两固定5000端点评测尚未执行。旧环境遗漏仅修复resource wrapper，方法Python源未改，不当作新方法贡献。

v20@2000的共同动作指标仍混合且接近匹配基线；新固定C0光学目标比自身初始低12.07%，旧2k固定C0没有测量保持unavailable，不能以此宣布相对旧基线更好。71/142缓存只是验证数据资格与原生RGB准备完成，尚非142模型得分；只复用了10旧验证episode，不改训练数据/40闭环协议。

validation71缓存只重定向原v14渲染函数的plan/output namespace，函数体、相机旋转、raw状态/动作映射与proprio协议不改。CPU source预检只导入纯Python渲染代码，未初始化Mujoco/GL；GPU后才实际渲染。新161秒及后续缓存/离线验证GPU需另计到本轮总费用，冻结E532报告原队列计费范围不扩写。

validation71是分开的离线验证覆盖扩展：原71保留episode全用、142原25%/75%窗口；不向训练加入验证episode、不增加独立示范计数、不改变任何方法或40闭环案例。先复现原20输入/指标再测142均值，二者不拼接。缺失原生RGB/proprio的122窗口在真实渲染/终审前保持not run。

v20真实1000：新/旧固定C0光学误差0.09184063/0.09155178，旧值来自实际v17只读诊断，不是由OWN-clean误差或缺测500插值。动作/视频曲线近乎重叠，不能把两组共同的续训进展归因于目标来源改变；固定C0分支从初始化下降5.38%仍不构成收敛或控制收益。

补充录像审阅是已暴露v19两个对照的全部gain/loss并集、8case的outcome-selected诊断，不作为新性能分母。只实际看5个固定pre-action槽位，终止后帧unavailable；没有完整视频/人类审阅或同状态因果声称。它未证实教师/clip导致某失败，也未发现可复现代码错误；当前v20配方保持固定。

v20后续priority规则沿用已冻结开发协议，不是新方法、显著性检验或目标完成标准。未过门槛只要求读现有曲线与全部40录像再决定一个控制变量，不自动加训练步数/seed或扫权重；四个谓词边界测试明确为synthetic correctness checks，绝不写入实际性能分子分母。

v20@500报告中共同OWN-clean memory误差与固定C0目标误差分开展示；前者比较学生自身clean/aug一致性，后者看相对冻结C0参考。旧基线固定C0@500没有测量，保留unavailable；不能拿moving-target训练loss与fixed-target训练loss直接排名，也不能把少量离线下降称为控制收益。

v20只读录像补充只消费既有40新＋40旧评测录像，不进入模型/训练/评测机制。全部40case无结果筛选，固定pre-action帧；终止后的固定帧标unavailable，最后帧不冒充terminal observation；起点/RNG配对不等于后续同状态，AI与人类审阅分别记数。方法源、teacher、head、LR和损失权重不改。

# v20实现范围

主对照为同336张量的v16 Memory；只改训练目标来源（moving student clean → fixedC0），不是把移除Theia P的系统差异归因一个loss。所有actor/reader层、相机/时间/latent位置/归一化/采样保持原状。参考C0同当前RGB/指令/初始未来Gaussian，无真实未来，不是S-VAM自生成完整视频的目标，也不是原AGRA完整复现。

固定指教师函数参数不变，不指不同噪声下目标张量相同。额外前向仅用于训练loss，推理没有教师/投影头。C0见过libero_all，后训练只LIBERO10。C0并非最优或真实未来；正控制收益尚未测量。

资源重试retry1只改namespace、既有节点排除与设备健康测试；10个方法Python文件逐字节一致。首失败0更新不当作方法结果。当前CUDA/模型转移已通过，优化/恢复/闭环尚未完成。参考仍是同当前RGB与未来Gaussian，原动作专家/层/LR/目标权重不变。

真实smoke终审通过：old336/optimizer/actions严格等值；新目标非零video/reader梯度且teacher稳定，原生推理不依赖训练参考flag。4窗32次拟合总目标−1.404%，C0误差仅−0.0246%；不能宣布alignment充分或控制收益。完整训练独立C0，不继承诊断。详见retry1/smoke_completed_findings.md。
