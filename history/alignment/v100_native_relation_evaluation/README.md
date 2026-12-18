# v100：原生关系方法固定5000的开发评测

CPU7169094已COMPLETED0:0/133秒，检查真实140案例/全部canonical哈希、原guard路径、继承counter/cache/RNG重置、预算lease和失败保留、实际旧成功/520步失败审计及旧结果拒绝冒充v100、未完成训练时拒绝部署。没有实际GPU部署或新rollout成绩。

容量CPU7169111等待训练独立CPU7168948与上述测试；clean数组7169112（0/1/2=none/current/future，各20例，最多3H100）等待容量；60例独立汇总CPU7169113等待数组。全部是PENDING依赖，不能算完成。模型必须三组都真正训练到5000并经CPU核验，代码拒绝1000/2500分析点或latest回退。

## 固定模型和动作路径

只加载v99三臂的固定5000完整FP32/AdamW/RNG gzip checkpoint，并核对原始压缩/未压缩来源。独立恢复实际336个FP32可训练张量到同C0；原动作DiT/QVLoRA和视频LoRA/八原生多层残差保留。没有32预测支路、teacher或loss-only projector在线执行。不是完整随机actionhead，也不是原ARPS/AGRA完整复现。

真实GPU恢复会检查全部逐参数值、实际9查询、8个原动作位置0..7、32次读取对应8读层×4采样步、每个memory为784×2048、冻结后物理动作精确相同。只有完成后才写GPU部署contract；CPU检查不替代此项。

## 案例与配对

在v99训练结果前已锁定的140例/模型：20clean、光照40、背景纹理40、传感器40；仅LIBERO10/Long已暴露开发子集，非完整Plus、未见final或v3正式表补跑。旧3278正式结果和所有历史checkpoint不改写。

只先提交60clean。独立结果审计完成、AI实际审阅后，才允许创建OOD准入并提交剩余预锁360；当前没有OOD准入或OOD作业，不能把未来计划记为已运行。模型固定5000，不根据新OOD选checkpoint或换案例。

同案例相同原始初始化7/8、physics seed7，10步原warmup，8动作重规划；每trial重置counter、reference cache和RNG，video7+chunk/action8+chunk。起点及随机规则配对，动作执行后状态自然分歧，不称全轨迹同状态。实际每allocation先2任务×2零动作strict RGB/物理状态资格，再模型恢复与IPC；raw初态/第一RGB在未放宽的canonical guard之前保留。

## 执行、失败和来源

复用v3.run_trial/v33.renderer及原Policy。只新增模型pin/真实读取观察/第一输入和本family元数据。历史结果不能通过v100 family校验，fixtures只用来测审计器，不计新成绩。真实520步失败不重跑；基础设施exception不伪装策略失败。已有完整raw结局可显式resume复用，未完成目录/failed lease需先实际进程/Slurm核查，不能按超时偷租约。

原Budget跨进程锁/最多4条正在写/每条224MB预留保持，直接采用已经证明的atomic.partial完整重扫，避免重现旧v94扫描竞态；永久文件消失仍报错。所有资产放Shared独立v100目录，个人仅代码小日志。全Shared400GB重新扫描在三组训练真正结束后进行；额外模型写入不藏在评测预留中。

H100/8CPU96GB，clean每job2小时；CPUplatinum8462y+符合canonical环境。按历史0动作输入错误预先排除node010-25、011-28、012-8；不是按策略成功率挑节点，不宣称已确定历史RGB根因。没有累计GPU小时上限。

执行identity `6001b911119d4583cffc524f58c08d7fd7c8f29c527b9245238149f0ee88d3ce`，模型科学identity `f2f8347ea40ed41e8bd62551d7e7cc2398493e3b32cae70f6a3be361a2a1530f`。

[CPU真实回执](CPU_completed.json) · [预锁科学/执行来源](execution_plan.json) · [实际作业依赖与提交](jobs.json) · [严格恢复](inference.py) · [实际结果审计](audit.py) · [主训练](../v99_native_relation_main/README.md)。尚不存在的GPU/结果完成回执表示尚未完成。
