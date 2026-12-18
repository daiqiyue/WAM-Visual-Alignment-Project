# ARPS-Cosmos：三组同结构真实实验

用户已授权下载V-JEPA2、完整C0 GPU检查，以及clean LIBERO10训练后在LIBERO-Plus开发集评测。动作创新量加权保持0。

三组为none（无额外视觉loss）、current（当前表示监督）、future（两范围未来绝对表示+变化监督）。相同32状态接口、原生动作DiT和LoRA、初始化、数据及训练曝光量。各自从C0开始20k，不继承16资格权重；新模块1e-4、video/action LoRA1e-5、batch1/accum1，固定20k终点评测。发布C0见过libero_all；后训练仅308clean LIBERO10 episodes，71独立episode级验证。

已完成：锁定教师下载及真实GPU检查、512训练窗口统计、完整C0校准、三组真实16更新和全状态恢复/无教师采样的GPU与独立CPU核验、严格部署/IPC/reset检查。三组主训练现已实际更新且首16条精确复现资格；后续段和420开发评测由已运行的限定接续器执行。完整20k和新闭环结果尚未完成。

预锁140开发例/组：20clean+120光照/背景/传感器，共420新rollout。首20基础设施通过后继续全部120，不依成功率决定继续；真实step-limit失败不重跑。起点/随机数规则配对，动作后轨迹可自然分歧。使用旧开发数据，不称完整LIBERO-Plus或未见final。

所有权重、统计、checkpoint和视频在课程Shared；整个目录上限400,000,000,000B。初始375.515GB，本轮完整范围预留15GB（条件约390.515GB），保存/评测前继续全目录检查，不删除旧结果。只保留单格式1.304GB教师，不生成全量多层hidden缓存。

执行器只运行本轮三组固定20k/420开发评测，遇真实错误保留日志并停止自动重试。计划、运行、完成和失败以证据文件区分。

[最新状态](STATUS.md) · [冻结科学协议及案例](experiment_plan.json) · [执行器](pipeline_status.json) · [GPU/CPU作业](jobs.json) · [真实教师检查](pretrained_teacher_interface.json) · [校准](calibration_completed.json) · [空间预留](resource_reservation.json)。主训练/闭环结果尚未完成。
