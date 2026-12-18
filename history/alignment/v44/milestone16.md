# 16步GPU恢复已通过；512拟合运行中

修复后零权重7088498与正权重7088499均COMPLETED0:0，各完成16次更新及两次重复下一更新恢复探针。全参数、optimizer、RNG、损失精确恢复；原生4Euler×8层路由，8×7动作块重复一致；策略执行没有调用教师标签。

零权重前16条更新精确复现旧Theia对照。独立CPU7089001通过：锁定/latest与原失败作业保存的step16，在340个训练张量、optimizer、RNG、coverage、initialization、sources上全部一致。原失败确实位于恢复检查，修复没有改变训练计算。全部原源码/失败/权重保留。这里只核验cold-start的真实恢复；后续full段跨端点恢复仍须逐段独立核验。

新GPU分配525+619=1144秒（0.31778GPUh）；含本分支此前两个失败及校准为2521秒（0.70028GPUh），不包括仍运行的512。大部分墙钟包括C0加载、全共享目录容量扫描和验证，不能把16次update的数十秒当完整GPU费用。

512步资格7088500已RUNNING，但小样本拟合是否低于实测zero-change参照仍未知；资格CPU、真实视频参数差异及部署检查仍需通过。20k主训练和140条新开发评测尚未运行。不能因通过smoke声称对齐学会或控制收益。

[GPU与成本证据](milestone16.json) · [340张量独立审计](zero16_v2_independent_verified.json) · [原问题](failures/restore_origin_attempt0/README.md) · [运行作业](jobs_v2.json)
