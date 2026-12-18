# v20 当前状态 · 已退出研究主线

2026-11-11 按用户要求撤下针对评测扰动设计的训练路线。本版本相关策略权重已删除。v14 的光度增强对照权重作为历史参考保留。v28 和 v31 原为只读诊断，无新增策略权重。历史结果、日志、录像和冻结源码快照保留用于审计。

[清理范围与实际执行记录](/path/to/Conv_AI/alignment/cleanup_20261111/README.md) · [当前视觉编码器对齐入口](/path/to/Conv_AI/alignment/VISUAL_ENCODER_ALIGNMENT.md)

以下保留旧状态快照。

---

真实2500曲线已完成（CPU6913595/29秒、2图实际AI查看）：clean动作-0.633%、光学+0.661%、背景+1.738%、视频-0.096%，仍无明确优势。新固定C0目标比自身初始低13.746%，旧2k/2.5k固定C0未测不可补造。当前同一训练6911229实际RUNNING，读到3390/5000更新；新40闭环未运行，成功率空。验证71/142原生及光学数据输入已实际通过（CPU6913594/96秒），原20输入/标签/背景/增广一致，模型原20指标GPU复现与扩展142统计仍not run。旧CPU导入69秒失败、观察器QOS提交数50上限失败均保留且已恢复；模型/协议不改。入口training2500_findings.md与diagnostics/validation71/loader_optical_completed_findings.md。

真实2000验证与全部71/142原生缓存均已完成：对Memory，clean动作-0.422%、光学-0.202%、背景+1.774%、视频-0.017%，仍无明确优势；两组308训练episode/1987窗口、1940有效视频更新，RNG/模式/C0稳定性通过。缓存新增61/复用10个保留episode，GPU1001秒、CPU全审11秒通过；仅1图AI查看、人类0。扩展模型验证尚未运行、数据loader/光学缓存待接入；原完整5000 GPU6911229继续，40新开发rollout未运行，成功率空。入口training2000_findings.md及diagnostics/validation71/cache_completed_findings.md。完成GPU部分2267秒=模型smoke/首故障1266+数据1001，运行完整训练另计。

validation71原生缓存smoke已实际通过：GPU6913046/161秒、CPU6913047/9秒，1个保留episode/2窗口/10真实帧；物理/proprio/RGB恢复精确、非恒值图像与可见背景变化通过，1图实际AI查看、人类0。四个缓存GPU6913048/49/50/51已实际RUNNING，CPU6913052等待；旧10episode与smoke结果复用、不重渲染。扩展模型验证not run、0新策略训练/rollout，原完整6911229继续。161秒为独立验证数据队列，后续成本与冻结模型队列分开后合计，不能漏计；入口diagnostics/validation71/render_smoke_findings.md。

独立验证覆盖CPU补充已实际完成：全部71保留episode/142确定窗口的数据与标签可用、训练交叉0、原20动作/掩码精确一致；缺61个episode/122窗口原生RGB/current proprio，扩展验证not run，不混旧RGB。固定只比较两5k终点、指标和全窗口在新闭环结果前锁定；旧20曲线和40案例协议不改。0新GPU/训练/rollout，当前完整6911229继续。入口alignment/v20/retry1/diagnostics/validation71/qualification.md。

v20真实1000验证与曲线已完成（CPU6912524/26秒、2图实际AI查看、人类0）：对moving Memory，clean动作+0.051%、光学-0.192%、背景-0.384%、视频+0.008%；固定C0光学误差比基线高0.315%，比自身0步低5.382%。两组均308训练episode/999窗口、964有效视频更新，曲线近乎重叠，未见明确优势或收敛证据。1000checkpoint已保留/哈希、RNG/模式恢复和C0稳定性通过，独立完整恢复待5000；原6911229继续，40新开发rollout未运行、成功率空。入口training1000_findings.md；固定5000和预定评测不改。

旧v19低Theia全部结果变化录像补充已完成：CPU6912248/56秒，8case/24已有video、8张图实际AI查看、人类0、0新GPU/rollout；旧结果表与11301GPU秒不改。低Theia保留clean微波炉与恢复一个背景成功，但新增黑碗/抽屉、双壶晚期失败等，阶段推进不等于任务完成；稀疏帧不能定位具体predicate根因，不延长520或重跑。报告alignment/v19/diagnostics/changed_case_videos/report.md。原v20固定C0完整5000 GPU6911229继续，配方/协议不变。

既定开发判定规则已变为CPU自动汇总：在新增闭环结果之前冻结，与E532原规则相同（净OOD>=3、净正任务>=2、clean>=匹配Memory9/10），只决定复核优先级。实际读取80历史配对及4个明确标记为非测量的谓词边界检查通过；CPU6912104依赖既有6911255再等实际评测CPU终审。目前新决定not run、不自动提交训练/GPU/rollout；原5000 GPU6911229继续。其他项目WAM_Steering_new作业只读核对、未改动或计入成本。

v20真实500验证与CPU整理完成：20窗口/10episode共同起点与500访问/增强精确配对。相对moving Memory，clean动作+0.67%、光度+0.15%、官方光学-1.20%、背景-0.75%、视频+0.04%；新固定C0光学目标相对自身0步-1.32%。500样本/308episode、481有效视频更新，global norm>1新44/旧45；RNG/模式恢复与C0稳定性实测通过。500checkpoint已保留并哈希，未冒称独立恢复完成。完整5000 GPU6911229继续，新控制成绩仍空；固定终点不改，不能由两点宣称平台/收益。入口training500_findings.md；旧基线固定C0@500 unavailable。

新增CPU只读录像整理：全部40案例×2模型、固定0/128/256/384及最后pre-action帧，规则在新控制成绩之前锁定；四类各首个旧录像实际预检通过。CPU6911789依赖既有评测调度6911255，之后仍要等真实评测终审才抽帧，当前not run；0新增GPU/rollout，不选只失败例子。原5000训练6911229继续，旧结果不改。

实际full前缀核验（00:50UTC）：同一GPU6911229已76/5000动作更新，前16步的9字段及初始C0 RAM锚点与自己smoke精确相同。去掉首10步的实测更新均值2.397秒；只算更新约3.33小时，不含初始化/验证/保存/恢复，不能当完成时间承诺。完整训练、终审和40开发评测仍未完成，新成功率为空。仅CPU只读核验，未启动额外GPU或rollout；GPU小时软上限为null。

v20固定C0目标已完成真实smoke并终审（GPU6911227/940秒、CPU6911228/26秒）：原Memory16步336参数/完整optimizer/动作精确等值；新目标16步恢复、C0稳定性、原生采样与4窗口32次诊断后恢复均通过。完整5000 GPU6911229已独立C0实际RUNNING，未继承smoke；40开发未运行，新成功率空。首CUDA失败326秒保留，已完成GPU共1266秒，训练成本未定。入口[smoke报告](retry1/smoke_completed_findings.md)、[当前状态](continuation.json)。旧Theia17/30无收益、v3final不重跑、140预留不运行、目标未达；下方旧进度历史。

原方案/记录（历史）：

v20 implementation_started。student/objective已写，CPU语法/结构通过；训练driver/来源freeze/实际GPU测试尚未完成，没有提交训练。权威scope_plan.json。旧v19全结果见../v19/completed_findings.md。
