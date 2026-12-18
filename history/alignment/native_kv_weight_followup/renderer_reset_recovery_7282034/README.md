## 2026-11-24T12:02:35.161827+00:00 替代分配的严格GPU资格实际通过

新GPU7282390在compute-node实际RUNNING；原四次canonical reset逐字节精确、IPC物理动作逐字节精确，worker已进入实际scoring。现有40个有效案例哈希未变，83科学源码与实际恢复wrapper SHA已核对。新分片尚未审核，不将资格通过当作策略成功率。

这是该替代分配的操作恢复，原010-20分配图像差异根因仍未确定；旧失败和371秒费用保留，不宣称修复了已证明的模型或驱动错误。

[实际资格与源码凭据](GPU_requalification_verified.json)。

# 零策略动作的canonical图像检查失败与恢复

更新时间：2026-11-24T11:54:54.466762+00:00。已有40条有效评测保留：clean19/20、固定OOD前20为16/20；剩余100例按原清单继续。

## 实际错误

GPU7282034在compute-node的第一条canonical clean reset中失败，Slurm FAILED1:0/371秒。尚未加载策略或进行策略动作，0条scored rollout。物理状态123项FP64、proprio8项FP32和指令均逐值相同；图像未通过原来的逐字节检查。调度CPU7281203及监督CPU7278371随后正确检测终态并失败退出。

CPU对比实际失败数组和此前已通过canonical的数组：外部RGB不同10483/196608元素（5.33%），RMSE2.17348、最大差118；腕部4144/196608（2.11%），RMSE1.47159、最大差81。没有把这些差异当成可忽略的舍入误差。根因尚未确定，现有证据不足以说是驱动、硬件或模型错误。

失败运行目录、日志和初始化NPZ保留原路径，另有字节核验归档。没有删除旧文件或放宽图像/动作容差。

## 实际恢复

新GPU7282390仅替换失败的shard2，采用原EVAL_GPU.sbatch并增加该节点排除，原三个排除节点保留；目前以live_jobs_after_submission.txt和实际Slurm为准。新CPU7282391运行resume.py包装原评测控制器；除给后续shard2–6增加同一节点排除，其余原参数保持，shard0/1被范围检查拒绝重复提交。新监督7282392复用原queue_aware_tail.py+recovery_tail.py。资格、训练及三个审核的原六个ID保持。

本地范围fixture实际执行：0Slurm调用、0GPU调用，检查五个未完成shard只新增exclude参数，拒绝已完成0/1和非法7；它不证明新的GPU渲染已合格。新GPU仍须重新通过原四次精确reset、C0前缀、checkpoint、IPC和逐trial重置检查。恢复检查尚未通过前，不写为恢复成功或新增完成。

83项原科学源码SHA不变，但运行入口新增了基础设施wrapper；不能只引用旧83项而省略该入口。submission_admission.json和controller_admission.json记录wrapper、批处理、原控制器及监督源码SHA，local_scope_fixture.json记录实际CPU范围检查，submission_progress.json保存每次授权队列提交及新ID。

## 成本与成绩边界

失败GPU371秒另计评测成本，后续正式费用汇总必须加上，不能只累加dispatch中替换后的七个有效GPU ID。0条策略失败和0条有效结果重复。原20条clean及首批20条OOD的真实失败均保留。新有效成绩仍只能由相同checkpoint/protocol的审核产物产生；本次基础设施恢复不作为alignment方法贡献。

下一条可执行状态命令：`squeue -j 7282390,7282391,7282392`。

[原始错误与逐文件SHA](archive.json) · [CPU像素差异](CPU_pixel_comparison.json) · [实际提交](submission_progress.json) · [提交前源码和权限范围](submission_admission.json) · [零GPU范围检查](local_scope_fixture.json)。
