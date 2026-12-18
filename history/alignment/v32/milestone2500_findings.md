# v32 实测2,500步：目标仍有进展，公共对照仍无一致优势

CPU6962887实际完成16秒，三张图实际AI查看，人类审阅0。原GPU6961324继续RUNNING。本次仅读取已经保存的验证、checkpoint和原始日志，0新GPU测量、0新rollout。全部2,500访问与三个对照的sample／task／episode／augmentation及视频有效性精确相同；308训练episode、1,987合格窗口均已覆盖，背景1247次、官方外部光学1253次。独立验证episode划分不变，不能将重复窗口／噪声当独立示范。

| 公共验证损失 | v32 | 相对增强 | 相对Memory | 相对v30 |
|---|---:|---:|---:|---:|
| clean动作FM | 0.026168 | +0.200% | −0.088% | +0.023% |
| 背景动作FM | 0.205658 | −0.561% | +11.257% | +1.005% |
| 光学动作FM | 0.049529 | −0.416% | +1.122% | −0.200% |
| 视频FM | 0.129983 | +0.273% | −0.163% | +0.036% |

越低表示误差越小。相对增强背景／光学略低、clean／video略高；相对Memory背景明显更高，光学也更高，clean／video略低。所有12项比较保留，没有一致离线优势，不能将小幅loss差异说成OOD成功率收益。

| 示范动作终点验证MSE | 2,000步 | 2,500步 | 后500步变化 |
|---|---:|---:|---:|
| clean | 0.005216 | 0.004823 | −7.52% |
| photometric | 0.014537 | 0.012203 | −16.06% |
| background | 0.078439 | 0.061350 | −21.79% |
| official optical | 0.010831 | 0.010758 | −0.68% |

固定20验证窗口／10个episode上目标误差仍有进展；光学只在最近一段近乎不变，不能仅凭一段就宣布平台或收敛。整体进步不能分离原主FM与新增辅助loss的作用，旧基线对应expert endpoint MSE仍为unavailable。五个实际验证点与全部2,500个训练raw点（含spikes）保留，线段仅连接实测点，中间未测。损失及梯度范数有限，健康数据单独保留。

真正的辅助优化目标是已有归一化示范动作标签MSE，原mask／前7维，GT动作只进loss；保留的mean_alignment_loss和moving-clean scope是公共诊断，见LOSS_FIELDS.md。checkpoint保存／哈希绑定不代表已额外恢复或GPU补测；完整5,000端点仍待实际终审。不是新在线教师或原论文完整复现。

Slurm CPU观察器6962665正常完成752秒并自动提交本次分析。下一固定3,500步用相同观察逻辑及新回执，CPU6962956。原GPU未重启，不改λ／head／LR，不按中期点选择checkpoint或自动扩大seed／步数。40开发rollout、142验证和全40四模型录像审阅仍等待完整训练终审，新成功率为空。旧v30为clean10/10、OOD22/30，匹配增强9/10、24/30；旧正式3278与140预留不动，目标尚未达到。

证据与图：monitoring1/evidence/milestone02500/admission.json、recorded_points.json、actual_AI_figure_review.json、actual_prefix2500_health.json、validation_common.png、expert_target_validation.png、training_prefix_raw.png。
