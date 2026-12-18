# 完整视频动作条件前向：训练/推理模式补测完成

UTC 2026-11-18T18:41:30.768603+00:00。GPU7160784与独立CPU7160785均COMPLETED0:0。

C0与固定旧none20k：4个旧验证窗口、2个episodes、两种原种子规则；16组配对、48次视频前向。flow、H8/H17/H27及learned32/native784路径的规范化和环境动作全部数值/字节一致，最大差0。实际hook核实相同输入、训练模式及梯度开关，训练参数前后指纹不变。0 backward、0更新、0新rollout。

只覆盖旧C0/none20k和两个任务，不能宣称覆盖全部数据或排除所有错误；不检查不同输入的训练/执行分布是否相同。结果未支持完整视频模式不一致是clean退化解释。原同权重784输入恢复5/20→20/20仍是主要直接证据，不将其归因于alignment。

[实际报告](/path/to/shared/assets/cosmos_visual_alignment/v81_video_mode_audit/GPU_7160784/findings.md) · [实际GPU记录](/path/to/shared/assets/cosmos_visual_alignment/v81_video_mode_audit/GPU_7160784/completed.json) · [独立CPU核验](/path/to/shared/assets/cosmos_visual_alignment/v81_video_mode_audit/GPU_7160784/CPU_verified.json) · [原始计划](plan.json) · [成本与结果审计](final_accounting_and_result_audit.json)

首次新脚本返回值处理错误：GPU7160681 FAILED1:0，460秒，完整源码/日志归档attempt0_failed_7160681；依赖CPU7160682未执行取消。修正后真实helperCPU契约和精度单元检查通过。成功补测488秒，合计948GPU秒（0.2633小时），包含加载/检查，非纯推理耗时。原checkpoint和v3/v4/v80结果不改，未生成新训练checkpoint。

闭环固定评测仍继续，最新核验409/420，三组完整OOD对比尚未生成。
