# v14方法与完成结果

三组共享同一C0初始化、原生action DiT、八个已有深度reader、video/action rank8 LoRA、LR1e-5、336可训练张量、同2000访问/1987窗口/308训练示范及固定20独立验证窗口。所有模型自己的video和action部分联合训练，不是把旧action head不加训练地接不同视频权重。

A：native clean＋原v8光度增强，辅助权重0；B：同状态程序支持面背景＋相同光度增强，辅助0；C：同B数据，加读取相对MSE0.1。第二−第一测数据，第三−第二测额外对齐。新原生RGB/proprio域与旧LeRobot域不同，不能将旧/新域差异当作alignment因果效果。

目标为自身clean前向stop-gradient读出；原native cross blocks0/2/4/6/8/10/12/14投影/dropout后、残差加法前，末8个动作token，原PE0..7不移位。共享action噪声、时间与video future初始Gaussian。H17＋0/4/8/12/15/19/23/27层残差reader是动作实际读取路径，相关video/action LoRA均更新。真实future RGB只进入原视频loss，不进入action条件。

最终A clean/OOD10/10、19/30；B9/10、18/30；C9/10、17/30。C比B的验证背景动作FM低20.15%、自身移动target读取MSE低约51%，但OOD净少1，不能称为控制改善或固定teacher语义学习。三组源、梯度、全部loss/参数恢复、推理、120case与配对终审均已完成。

调度修订只更改模型就绪后的执行顺序及每模型实际权重/CPU证书SHA绑定时机，原183源不变，196源新合同与原40病例/RNG锁定。所有原始与失败记录保留，原CPU6888965取消防重复。完整结果completed_findings.md，有限AI录像观察video_source_findings.md。

下一步../v15仅补齐A数据上的同一读取对齐，独立C0、固定0.1和2000，其余组件不变。属于查看开发结果后制定的缺失对照，不是原论文完整复现或新正式测试。尚未运行。
