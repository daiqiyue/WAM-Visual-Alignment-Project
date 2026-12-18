# 新独立预测读取：固定5000 clean开发结果

全部结果先通过来源、实际动作数组和起点字段核查；真实超时失败保留。

| 模型 | Clean |
|---|---:|
| none | 19/20 (95.0%) |
| current | 19/20 (95.0%) |
| future | 20/20 (100.0%) |

历史native7500三组各20/20，仅为不同结构/预算的历史参照。新三臂才是本轮匹配比较。

- current 相对 none：0胜、0负，净+0.0个百分点；完整case IDs在summary.json。
- future 相对 none：1胜、0负，净+5.0个百分点；完整case IDs在summary.json。
- future 相对 current：1胜、0负，净+5.0个百分点；完整case IDs在summary.json。

一个seed、十任务各两个已暴露起点。没有新OOD成绩，不能推断鲁棒性；20/20也不能外推普遍100%。没有自动写OOD准入或提交续训。
