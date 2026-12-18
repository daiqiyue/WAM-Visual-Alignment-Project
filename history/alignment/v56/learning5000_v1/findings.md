# 两组真实首5k：动作验证差很小，位置目标尚无额外拟合证据

两组GPU和独立CPU全COMPLETED0:0，各4877不同窗口/全部308clean训练episodes；71独立验证episodes/142固定窗。所有340参数、optimizer/RNG/下一更新、无teacher/projector原生采样通过。全部10000条训练记录和7个真实验证点绘制，六面板已实际AI查看，无人工审阅；视频验证未测，不填补。原绘图计划路径构造错误保留并在CPU依赖等待期间修正，已有CPU7111010没有重复提交，实际110秒完成。

| 设置 | 动作验证FM | Theia point cosine loss | Theia变化图KL | Uniform图KL |
|---|---:|---:|---:|---:|
| uniform |0.004273901|0.377594268|1.552608822|1.409703418|
| motion |0.004255955|0.377594700|1.555070272|1.415598370|

motion动作FM相对uniform低0.4199%，71episodes中44较低27较高，验证有反弹。两组sample/eligibility mask逐条完全相同（各4962/5000符合attention训练条件），初始验证逐项相等。motion的Theia变化图KL反而略高于uniform，不能说已学到额外有用位置语义。教师point拟合显著进展不等于attention目标或控制受益。

两组主训练首5k共4.5625分配GPU小时（uniform9375秒、motion7050秒），不含旧资格或历史Theia目标生成。两者新编码/feature磁盘写入均0，完整目标payload核对23944次/组；分配时间不同包含I/O/初始化等，不能归因于目标算法计算量。后续两个10k段已按原锁20k计划提交，不据该小差异改配置/选checkpoint。新v56闭环仍0，需各20k真实完成后固定140案例/模型。

[全部原始点/来源/71episode配对](results/summary.json) · [曲线](results/curves.png) · [图像实际查看](visual_review.json)。
