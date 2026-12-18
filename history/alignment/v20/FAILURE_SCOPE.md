# 首次v20 GPU检查失败范围

GPU6911022在compute-node分配到H100，完成C0加载后于model.to(cuda)失败：CUDA-capable device(s) is/are busy or unavailable。尚未到video/action LoRA或reader构造，0次动作更新、没有训练checkpoint或rollout。326GPU秒完整计费。CPU6911021/143秒的源/实际20验证＋6训练输入检查通过；CPU6911023/10秒拒绝未完成训练，符合门控，不是第二个独立模型故障。

放宽既有节点排除仅基于“纯训练不用EGL”的假设，范围过早扩大；当前证据不能断言黑名单节点仅有EGL问题。重试恢复既有7节点排除，并在模型加载前做实际CUDA小矩阵运算检查。未知设备忙的底层成因，不把它当作alignment或数据问题。

原训练97b979...与评测276688...来源、日志、失败status均原位保留。只取消本轮从未运行的自身依赖6911024/6911025/6911160。下一执行路径retry1，保持学生、目标、动作架构、LR/clip/数据/预算不变；不覆盖失败，也不把排队算完成。

最小复现证据：jobs/smoke-6911022.log及outputs/memory_parity16_attempt0/native_official_memory/seed0/status.json，错误栈止于phase1/wrappers/models.py:193。下一可执行路径为新namespace的CPU预检→GPU健康检查/16+16/fit32→终审，完整训练仍需终审通过。
