# v25 逆衰减域对抗：完整开发结果（负结果）

核对UTC：2026-11-11T03:21:01.439309+00:00。训练、恢复、40新开发rollout、142窗口验证、完整输入审计、曲线和全40固定抽帧AI查看均已完成。该分支没有获得可信的OOD控制净收益，停止扩seed和续训；不是宣告整个项目完成。

| Setting | Clean | OOD | Light | Background | Sensor |
|---|---:|---:|---:|---:|---:|
| Augmentation baseline | 9/10 (90.0%) | 24/30 (80.0%) | 9/10 (90.0%) | 6/10 (60.0%) | 9/10 (90.0%) |
| Uniform Memory | 10/10 (100.0%) | 23/30 (76.7%) | 9/10 (90.0%) | 7/10 (70.0%) | 7/10 (70.0%) |
| DANN inverse-decay | 9/10 (90.0%) | 23/30 (76.7%) | 8/10 (80.0%) | 7/10 (70.0%) | 8/10 (80.0%) |

固定DANN0.1的同40参考是clean10/10、OOD22/30（Light9、Background6、Sensor7，各/10）。更强固定0.3此前也是10/10、22/30，旧负结果不改写。

## 配对关系，而不只是百分比

[
  {
    "control": "background_aug",
    "group": "Clean",
    "gains": [
      "clean_case008"
    ],
    "losses": [
      "clean_case009"
    ],
    "difference_pp": 0.0
  },
  {
    "control": "background_aug",
    "group": "OOD",
    "gains": [
      "plus_case025"
    ],
    "losses": [
      "plus_case009",
      "plus_case026"
    ],
    "difference_pp": -3.3333333333333335
  },
  {
    "control": "uniform_memory",
    "group": "Clean",
    "gains": [],
    "losses": [
      "clean_case009"
    ],
    "difference_pp": -10.0
  },
  {
    "control": "uniform_memory",
    "group": "OOD",
    "gains": [
      "plus_case014",
      "plus_case023"
    ],
    "losses": [
      "plus_case009",
      "plus_case026"
    ],
    "difference_pp": 0.0
  }
]

相对固定0.1，衰减新成功plus013（task4/table_27）和plus014（task4/fog severity9），新失败plus009（task3/light_49），OOD净+1；同时clean009（task9）新失败。两个OOD增益集中在同一个task4，不能称多个独立任务全面改善。相对Aug唯一OOD增益plus025（task8/table_2）与同task8的sensor plus026失败抵消，另有task3 light plus009失败，故任务净正向数为0。

相对Uniform，背景10个案例结果完全相同；OOD多成功014/023，又多失败009/026，净0，并新增clean009失败。因此没有达到预先要求的至少+2个OOD净成功、至少2个净正向任务及clean不下降，不改变规则以收纳本结果。

## 训练与机制边界

独立从发布C0开始，5000次保留更新，batch1，308训练episode/1987不同窗口；2509背景、2491官方光学增强更新。完整5000次sample/task/episode/augmentation/video-validity与Aug、Uniform、固定0.1逐项一致，71个episode隔离验证集未加入训练。C0先前见过libero_all，后训练仅LIBERO-10。
主要策略仍是原DiT4DiT动作expert，加相同video/action LoRA和八层reader；训练期分类器额外6张量。342参数/双optimizer/RNG恢复检查与移除分类器后的native动作一致性通过；部署336张量，无在线分类器/新视觉教师。
唯一因素是原共同1000步GRL ramp后乘min(1,1000/step)，末步约0.02；所谓固定0.1对照也使用相同初始ramp，后期才保持0.1。第一千步前的精确轨迹证明已有独立记录，不把复用证明计作新GPU实验。

## 离线验证与控制的区别

完整142窗口/71episode GPU6946975和CPU6946976终审通过；其中原20窗口313项公共标量精确一致。相对Uniform：clean动作FM+0.591%，背景+4.103%，官方光学−2.137%，photometric+4.494%，video约−0.005%。Memory MSE只是描述性指标，不是本方法训练目标；这142项不补算domain CE。
在20窗口曲线中，衰减没有重现固定0.1后期的背景FM反弹，但未转化为比匹配基线更好的控制。域分类器仍能区分clean/背景/光学；photometric balanced accuracy0.5是clean1与photo0组合，不是随机预测或不变性证据。

## 真实失败、录像与费用

40条有效执行、0基础设施错误；8条失败均是真实520步终止：clean009；light009/027；background019/022/028；sensor026/029。没有按成绩重跑。新开发结果不混入v3正式表。
全40案例的四模型、两个相机、预定0/64/128/192/256/384抽帧已实际AI查看；960个请求图格中732实际可用，提前终止后的空格保留。人类审阅0，完整视频播放0，不能把这些图称人类或全视频审阅。019/022/028背景共同失败仍在；027只在显示的四模型中共同失败，不扩大到已解决它的强0.3模型。图像只支持不同的运动/部分进展，不能证明唯一表示原因。
新增GPU分配：资格573秒，5000训练7785秒，40评测2795秒，完整142补测557秒，合计11710秒（3.25278 GPU小时）。旧参考不重计，无额外GPU图表成本。
各分片策略chunk耗时中位数0.2523–0.2549秒，8步动作一次重规划；排除渲染/IPC/加载，包含首条prompt编码。未保存全部逐chunk耗时，因此总体pooled median unavailable。策略进程Torch峰值记录22000140800字节（约20.49GiB），不代表含所有环境进程的系统总显存。

## 证据入口与下一步

[真实40条结果](evaluation/evidence/report.md)；[逐案例原始表](evaluation/evidence/by_case.csv)；[固定系数单因素配对](evaluation/evidence/coefficient_comparison.json)；[完整142](validation71/evidence/coefficient_decay_report.md)；[训练与曲线](training5000_findings.md)；[全40真实抽帧审阅记录](analysis/evidence/actual_AI_reviews_6946980.json)。
[成功率图](analysis/control_figures_revision1/evidence/control_figures_CPU_6947432/success_rates.png)；[全40矩阵](analysis/control_figures_revision1/evidence/control_figures_CPU_6947432/all40_cases.png)。
这是一个adaptive seed、10个task/init组、三类视觉扰动的LIBERO10/Long开发子集，不是完整LIBERO-Plus或新的未见测试。任务bootstrap区间仅描述，不是经适应性选择校正的显著性。相同起点与RNG规则不意味着执行后状态相同。
决定：关闭该衰减分支的扩展，保留全部负证据。当前仅继续已经在运行的独立C0协方差固定5000训练及其锁定40/142验证；不立即为得到正结果再开权重扫描，不动v3final或140预留。整体OOD接近clean目标仍未实现。
