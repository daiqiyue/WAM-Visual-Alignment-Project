# Clean运动加权：固定20k完成后的完整匹配验证

308训练episodes/17788不同窗口，独立71验证episodes/142窗。所有340参数、optimizer/RNG/下一更新、原生采样和无教师/权重输入执行通过。发布C0见过libero_all，后训练仅cleanLIBERO10。

| 设置 | 动作FM | 均匀Theia目标loss |
|---|---:|---:|
|baseline|0.004293432|unavailable|
|patch|0.004310172|0.279202343|
|motion|0.004338578|0.289313761|

相对patch，motion动作FM变化+0.6590%；71episodes较低30、较高41。

相对baseline，motion动作FM变化+1.0515%；71episodes较低34、较高37。

共同均匀教师读出loss相对普通Theia变化+3.6215%。运动加权目标与均匀目标不同，不比较二者MSE大小就排名。

四个5k主训练段实际共8.448分配GPU小时；不含资格检查及既有共享教师缓存生成，因此不是方法总成本。

固定140开发rollout已由原控制器推进，复用280旧匹配控制；完整成功率尚未得到，保持unavailable。这里不是控制收益报告，不能把辅助loss改善或动作变化当作OOD提升。不按中间val或成功率挑有利checkpoint，保留原20k锁定终点。

[全部71episode/10task配对、真实点和来源](result.json) · [20k独立核验](../main_endpoint_20000_verified.json) · [评测控制器实际状态](../main_controller_status.json)
