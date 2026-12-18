# validation71：原生缓存smoke实际完成

GPU6913046实际COMPLETED161秒，CPU6913047 COMPLETED9秒且审核通过。新增第42号原保留验证episode，2当前窗口、10个clean真实帧状态；归一化标签来自已核验的原split，未新增训练。

原v14 render_episode函数体未改，只重定向新plan/output目录；GPU CUDA矩阵健康检查通过。每个当前窗口的clean/background物理数组与proprio逐项一致、原始状态误差<=1e-12，恢复clean RGB精确；相机图像非恒值，背景确实改变可见像素。无策略动作执行或闭环rollout。

1张原生demo图已实际AI查看：两相机和0/2/4/6/8时序连续、图像非空；人类审阅0。这些是真实示范重渲染，不冒称模型生成的未来。图片和元数据见smoke_render_admission.json、smoke_AI_image_review.json。

四个后续缓存GPU6913048/49/50/51在实际CPU通过后放行，继续生成其余缺失数据；smoke episode复用，旧10验证episode只读复用。全71/142缓存审核与扩展模型验证尚未完成。

161GPU秒属于单独的validation71数据队列；后续全部实际GPU时间需另加到固定模型队列费用，旧冻结evaluation报告只覆盖其原模型队列，不冒充本轮全部费用。0新训练/策略rollout；当前原6911229完整5000训练/40开发协议不改。
