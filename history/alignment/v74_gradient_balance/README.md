# 零更新梯度平衡诊断

实际提交GPU7156952，最近状态RUNNING；尚无梯度结果。入口plan.json，SHA fa3f1bfaa027eb8279424f833b75f30541a677005a33aa7e4b4b0ac38041cc49。只解释为何两组1000步辅助验证几乎不动，不能预认定视频梯度主导、精度错误或已收敛。

固定C0future、current1000、future1000，4个原clean训练校准窗口[0,31,63,95]；即4unique windows、12组梯度测量。无新教师、无OOD输入、无策略更新、无rollout、不改变v72三组的20k计划。当前/未来辅助标签不同，不直接按loss大小排名。

分别量化动作、视频、未加权及加权对齐梯度L2和夹角，按videoLoRA、bridge、actorLoRA、shared/all参数分组；检查孤立模型的trainable fingerprint和固定readout不变。原生动作输入仍含future-noise slots，真实未来仅用于supervision与原video training objective。原始梯度不是AdamW实际参数步长；4个训练窗的夹角不是OOD因果证据。

checkpoint_pins.json记录Shared两个98.36MB的1000状态，CPU已核验step、所有336 FP32张量与optimizer计数，原live checkpoint未改。新diagnose.py/run.sbatch只读旧冻结源；科学code/数据/teacher/head/LR/λ均未修改。

CPU7156931原OOM源码/日志/回执在CPU_attempt0_failed；原因是继承源码清单含1.7GB旧CLIP权重，整块hash超1GB。只把CPU等待器校验改成8MB流式，保留完整SHA约束，实际1GB虚拟内存限制测试峰值35MB；CPU7156943真实completed0:0、24秒/30MB并提交唯一GPU。集群PropagateResourceLimits=NONE，不继承临时回归测试的虚拟内存限制。

若CPU或GPU作业出现读取超时，先检查同一handle；只有真实terminal才恢复CPU协调。submission_intent若unresolved，须核实Slurm receipt/队列后再操作，不盲重试。GPU诊断失败不自动重跑或修改主训练。全局目标未达到。
