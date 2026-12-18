# v16 smoke 已完成，固定5000训练已开始

GPU smoke6892917：COMPLETED，633 GPU秒；CPU6892918：COMPLETED，18秒，passed。两模型各16保留更新，全部参数/优化器有限，336 trainable tensors；所有下一步loss/参数恢复精确，原生四步动作8x7重复精确。

两组初始common validation及第一步primary/unweighted memory loss/增强完全一致；仅权重0/.1。辅助梯度到72个video LoRA张量、16个bridge张量（初始化out-projection），native head无直接辅助梯度，主action loss仍训练head。实际memory BF16、relativeMSE FP32。第一样本weighted aux/half-aug action H17梯度比0.00120668，只是单样本局部读数，不是平均强度或收益原因。

实测普通更新中位数1.435/1.446秒；单次更新阶段的Torch allocated峰值6.633/6.626GiB，不代表整个作业或整块GPU峰值。估计5000训练主体各约2小时，加初始化/7个验证点/存储，实际GPU小时以Slurm为准；没有用户总预算上限。

两组full独立重载C0，未继承smoke：增强6893179、memory6893181，实际RUNNING；CPU6893180/82待终审，调度6893183等待两者passed后才绑定fixed5000并提交两组40开发rollout。新成功率为空，未提前启动评测。

仅显示名从复制模板的2000改为5000，actual plan/训练参数/源码均未改。固定数据、5000终点与80开发案例仍在训练前锁定。目标尚未达到，旧v15负结果保留。
