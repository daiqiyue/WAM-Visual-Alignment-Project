# v26 相对协方差对齐：固定5000训练已完成，闭环尚在运行

GPU6945763已COMPLETED，CPU6945764终审通过。真实5000次优化器更新，训练GPU分配7770秒（2.15833 GPU小时）；内部elapsed7646.30秒不是分配费用。资格阶段454秒另计；独立只读七端点能量补查714秒另计，均不冒充动作训练更新。后续评测和142验证费用尚未结束。

独立从发布C0重新初始化，不继承smoke或其他方法参数。C0先前见过libero_all，后训练只用LIBERO-10。原native动作expert保留，video/action LoRA和八层reader共336张量训练，未从零重建动作头；没有新视觉教师、分类器或上线辅助模块。所有336参数/optimizer/RNG与同一下一步loss的恢复检查通过，native4-Euler重复动作精确一致。
零系数的实际计算图基线回归和正16步资格已在GPU6945480/CPU6945481完成；full记录zero-parity标记false仅表示该阶段未重复资格测试，不是资格失败。

## 唯一新目标与固定数据

每个实际actor memory M（形状1×784×2048）在位置维计算FP32无偏中心化通道协方差。对augmented的C(M)对齐本模型stop-gradient clean C(M)，按clean协方差平方范数归一化，八memory等权平均，lambda0.1。原0.5clean+0.5aug动作FM、有效clean视频FM、LR1e-5、clip1和native采样协议不变。784位置和八memory都不是独立示范。
CPU6948525实际逐条比较全部5000次sample/task/episode/augmentation/video-validity，匹配Aug、Uniform、DANN decay。覆盖308训练episode/1987独特窗口，背景2509次、官方光学2491次。71个episode隔离验证split不变，当前曲线测20窗口/10episode。

| 同5000步参照 | Clean action FM | 背景 action FM | 官方光学 action FM | Video FM |
|---|---:|---:|---:|---:|
| background_aug | +0.041% | -5.756% | -2.886% | -0.076% |
| uniform_memory | -0.693% | -1.104% | +1.035% | -0.085% |

负值仅代表离线loss较低。与Uniform的差异较小且各指标方向混合，不推断闭环净收益。3500到5000背景动作FM仍下降14.14%，clean仅下降0.486%；其他对照也在训练进展，不能仅凭下降决定延长预算。

## 辅助验证没有全面同步改善

| Step | Clean covariance energy | Background relative covariance | Optical relative covariance | Photometric relative covariance |
|---:|---:|---:|---:|---:|
| 0 | 2166172.413 | 0.594989 | 0.033468 | 0.336461 |
| 500 | 2077923.006 | 0.567003 | 0.033403 | 0.335519 |
| 1000 | 1855976.125 | 0.516816 | 0.033296 | 0.342010 |
| 2000 | 1561099.656 | 0.483728 | 0.028387 | 0.361225 |
| 2500 | 1626228.494 | 0.489844 | 0.023804 | 0.372504 |
| 3500 | 2176312.087 | 0.531710 | 0.017408 | 0.431741 |
| 5000 | 3309063.950 | 0.559042 | 0.011988 | 0.475761 |

光学目标持续改善，背景辅助误差先降后升，photometric变差；训练背景是native texture，旧验证BG还带固定photometric处理，photometric本身不是本轮直接训练家族。不能宣布所有目标已收敛或把数值更相似当鲁棒性。
clean能量5000步达到3,309,063.95，非持续下降。独立只读补查只在0/1000/2500测了三类匹配方法：2500 Cov能量反而比Uniform高5.83%。没有基线3500/5000能量补测，所以不把当前升高归为本目标独有的爆炸，也不以早期下降为由增加variance-floor。

## 已完成证据与正在执行的工作

Checkpoint SHA256：3af120b62af9ce0204e02064133db613edbb868a6d5cf45ab6828f644908e16a。绑定检查确认native评测使用此5000模型。
已完成：严格恢复终审、全部5000输入匹配、三张完整训练图实际AI查看、独立714秒七端点只读补查；8个旧同数据设置×40案例的320条只读汇总及图AI查看。没有新增旧模型rollout。
正在运行：40新开发rollout GPU6948533–6948536，CPU6948537等待；142窗口/71episode GPU6948538，CPU6948539等待；全40固定抽帧CPU6948547等待。九设置汇总CPU6948545依赖新模型严格评测，未填任何预测成功率。
这是已暴露的开发子集，三类LIBERO10/Long视觉扰动，不能称完整LIBERO-Plus或新的未见测试。不用v3final或140预留调参，不改固定5000 checkpoint，不根据部分成功率重跑真实520失败。

[原始完整曲线](analysis/evidence/final5000_CPU_6946320/learning_progress.md)；[恢复终审](evidence/full_admission.json)；[全部输入审计](analysis/evidence/full5000_input_audit.json)；[匹配能量诊断](energy_audit1/completed_findings.md)；[八设置旧结果](all_method_comparison1/evidence/completed8/report.md)。
执行决定：完成已经锁定的40/142；成功率仍unavailable，不因loss改善自动扩seed或增加训练。整体OOD接近clean目标尚未实现。
