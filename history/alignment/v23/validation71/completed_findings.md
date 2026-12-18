# v23固定142窗口端点验证：完成

GPU6931980实际COMPLETED0／354秒，CPU6931981实际COMPLETED0／24秒；142窗口／71保留post-training验证episode，原20窗口313项既有scalar逐项精确复现。C0发布模型见过libero_all，后训练仅LIBERO-10，验证未加入后训练；不声称C0预训练未见这些episode。
所有模型固定在预定5,000端点，两个旧控制只读复用，不重计旧GPU成本。没有新训练更新或rollout。142端点与原20窗口学习曲线分开，不把更换样本集合解释成时间退化或继续训练进展。
下表为新方法相对控制的误差变化。Micro平均142窗口，macro先各数据集任务内平均再等权平均10任务；这是离线loss，不是成功率。

| Metric | vs Aug micro | vs Uniform micro | vs Aug task-macro | vs Uniform task-macro |
|---|---:|---:|---:|---:|
| mean_action_loss | -1.821% | +0.417% | -2.028% | +0.472% |
| mean_photometric_action_loss | -4.006% | +0.793% | -3.843% | +0.784% |
| mean_official_optical_action_loss | -2.443% | +0.197% | -2.391% | +0.218% |
| mean_background_action_loss | -3.949% | +1.367% | -4.133% | +1.534% |
| mean_video_loss | +0.100% | -0.034% | +0.077% | -0.028% |
| mean_alignment_loss | -28.924% | +10.635% | -28.727% | +10.598% |
| mean_fixed_C0_clean_memory_error | +195.059% | -18.272% | +196.238% | -18.370% |
| mean_fixed_C0_photometric_memory_error | +10.033% | -5.066% | +9.715% | -4.997% |
| mean_fixed_C0_official_optical_memory_error | +3.546% | -4.428% | +3.784% | -4.437% |
| mean_fixed_C0_background_memory_error | -10.354% | -0.279% | -10.603% | -0.184% |

新方法四项动作FM在micro与task-macro都略高于均匀Memory，未给出额外离线优势。自己clean Memory教师随模型改变，自己的目标MSE不能横向当统一teacher的拟合排名。固定C0是共同诊断：相对均匀，clean距离较低约18.27%，却同时有已终审闭环clean9/10／OOD18/30（均匀10/10／23/30），进一步说明距离更近不能代替控制收益或因果解释。
原始绘图CPU6932002实际26秒，原两图已AI查看并记录真实标题／图例重叠。另存的布局修订CPU6932434实际18秒，两个修正图已实际AI查看；30个endpoint行及40个contrast行CSV全部byte-exact，原图／冻结源码／原CSV保留。仅调整图例／标题和新输出目录，无新GPU或模型测量。原先“图外legend可避免遮挡”是未经渲染验证的意图，本次原图实际仍重叠，已在独立修订中修正。

[原测量终审](/path/to/Conv_AI/alignment/v23/validation71/admission.json)；[原始配对窗口](/path/to/Conv_AI/alignment/v23/validation71/paired_windows.csv)；[所有原始端点及比较](/path/to/Conv_AI/alignment/v23/analysis/validation142_contrasts.csv)；[布局无数值变化证明](/path/to/Conv_AI/alignment/v23/monitoring/validation142_layout_revision1/completed.json)。

![动作及视频FM端点](/path/to/shared/assets/cosmos_visual_alignment/figures/v23_time_balanced_weighting/validation142_layout1_CPU_6932434/action_video.png)

![表示诊断端点](/path/to/shared/assets/cosmos_visual_alignment/figures/v23_time_balanced_weighting/validation142_layout1_CPU_6932434/representation.png)

不据此选早期checkpoint、扩大训练或改变教师／动作头／LR。当前v23预先扩seed优先门槛未通过；后续决策还要结合全部40视频抽帧审阅。v3final和140预留未用，整体目标未达成。
