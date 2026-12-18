# v6：多层视频读取、完整新动作头与 Theia 教师

这是新的开发分支，历史 v3/v4/v5 模型与正式结果不改写。Theia 只替换 AGRA 冻结教师，Cosmos 视频模型保留。
C0 视频基座见过 libero_all；新训练只使用既有 LIBERO-10 episode split。动作头完整随机初始化，不能称整个策略从零训练。

## 已完成的机制验证

- CPU 路由/梯度/相机时间映射/恢复测试：{'passed': True, 'tests': 4, 'errors': 0, 'failures': 0}.
- Theia encoder 严格参数加载：{'strict_encoder_restore': True, 'keys': 198, 'model_class': 'ViTModel', 'remote_code_executed': False}.
- 原生动作头实际 CPU 测试通过：True；重复同一 memory 时采样误差：0.0。八个输入深度均获得非零动作梯度。
- 视频 post-block 层 [0,4,8,12,15,19,23,27] 一一送入八个原生 cross-attention 层，H8 对齐表示直接被读取。
- S-VAM 保留已选 H17 decoupler 和在线当前参考；预测语义/几何经共享融合注入八路 memory。配套未蒸馏结构对照。
- 使用共享256宽、4层桥和原生 DiT-B，保留原生交替 cross/self 顺序及短视频 horizon；不是 AGRA 原论文完整架构复现。

## 实际训练状态

| 设置 | 状态 | 更新数 | 初始动作验证 loss | 最新动作验证 loss | 精确恢复 |
|---|---|---:|---:|---:|---|
| adequacy5000_attempt0/multilayer_baseline | completed | 5000 | unavailable | 0.134047 | True |
| fit512_attempt0/multilayer_baseline | completed | 512 | 1.17469 | 0.660664 | True |
| full_data500_attempt0/agra_dinov2 | completed | 500 | 1.17469 | 0.343857 | True |
| full_data500_attempt0/agra_theia | completed | 500 | 1.17469 | 0.336986 | True |
| full_data500_attempt0/multilayer_baseline | completed | 500 | 1.17469 | 0.334874 | True |
| smoke64_attempt0/agra_dinov2 | completed | 64 | 1.17469 | 1.10257 | True |
| smoke64_attempt0/agra_theia | completed | 64 | 1.17469 | 1.13941 | True |
| smoke64_attempt0/multilayer_baseline | completed | 64 | 1.17469 | 1.1313 | True |
| smoke64_attempt0/multilayer_frozen | completed | 64 | 1.17469 | 1.12949 | True |
| smoke64_attempt0/singlelayer_baseline | completed | 64 | 1.17512 | 1.17901 | True |
| smoke64_attempt0/svam | completed | 64 | 1.17469 | 1.14865 | True |
| smoke64_attempt0/svam_structure_control | completed | 64 | 1.17469 | 1.10812 | True |

动作验证来自固定20个 episode-disjoint 开发窗口；小样本拟合与扩数据 pilot 分开。不同教师的对齐 loss 不直接排名。
新控制评测：completed, 24/24有效；4/10任务开发子集，详见closedloop_report.md。
拟合、特征梯度和离线验证 loss 均不等于鲁棒性提升。

## 存储

- 迁移状态：completed；最终完整性审计通过：True。
- 新模型/数据/缓存进入团队共享空间，代码与环境留 personal。原路径通过链接保留。
- 详见 storage_report.md 与 evidence/storage_migration*.json*。

## 实验边界

初始 smoke/pilot/24条开发评测阶段实际6011 GPU秒（1.670小时），低于该阶段2小时上限。
随后单独锁定基线500→5000步充分性检查：训练最多8100 GPU秒，完成后4个固定clean案例最多1500 GPU秒；新增阶段上限2小时40分。
不自动扩展教师/S-VAM训练或正式多seed实验。额外阶段见 adequacy_report.md 和 evidence/adequacy_plan.json。
不把已暴露的 v3 final 用于选择新配置或 checkpoint；不因教师 loss 下降而宣称新 OOD 收益。

## 单独的训练充分性阶段

作业记录：{"training_job": "6843048", "training_status": "submitted; not completed", "created_UTC": "2026-11-06T14:30:59.059301+00:00", "training_max_GPU_seconds": 8100, "conditional_control_max_GPU_seconds": 1500, "plan": "evidence/adequacy_plan.json", "training_finalizer_job": "6843049", "control_job": "6845044", "control_finalizer_job": "6845045"}
500步三个设置clean/OOD均0/4，不能区分教师的控制收益。先只继续无对齐基线，结构、学习率、数据和动作协议不改。
续训与500步教师设置预算不同，不能作为alignment因果对照。
真实阶段结论：No teacher/S-VAM expansion is automatic; assess the fixed baseline adequacy evidence first.
