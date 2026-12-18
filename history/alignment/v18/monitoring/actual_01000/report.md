# v18：1,000步真实进展（尚非最终模型）

CPU6903761真实完成29秒。四设置各保留1000次原始更新，共4000行；验证仅实际0/500/1000点，同20窗口、10个独立验证episode，窗口ID完全一致。已覆盖308训练episode、999个不同训练窗口；不能把1000更新称1000独立示范。旧两组只截取相同进度用于比较，不重新训练。

| 设置 | Clean action FM | Optical action FM | Background action FM | Video FM | Memory相对MSE | Theia 1−cos |
|---|---:|---:|---:|---:|---:|---:|
| 增强对照 | 0.030206 | 0.065964 | 0.442617 | 0.163859 | 0.095945 | unavailable |
| ＋Memory | 0.029961 | 0.065147 | 0.428546 | 0.164085 | 0.090982 | unavailable |
| ＋Theia | 0.030481 | 0.064870 | 0.426765 | 0.163273 | 0.092444 | 0.599609 |
| ＋Memory＋Theia | 0.030541 | 0.064494 | 0.415585 | 0.163518 | 0.087124 | 0.598631 |

Theia相对增强对照：clean loss +0.91%，optical -1.66%，background -3.58%。clean方向略差、扰动方向略好，全部保留；这不是闭环成功率变化。

Memory＋Theia相对Memory：clean loss +1.94%，optical -1.00%，background -3.02%。clean方向略差、扰动方向略好，全部保留；这不是闭环成功率变化。

两个新分支Theia验证loss由约0.997降到约0.600，500→1000仍有实测改善；不能从早期3个点宣称5000步充分收敛或需要续训。没有因为这些值选择checkpoint或改配方，仍固定5000终点。

原对照／Memory在前1000步global norm超过1分别103／106次，新Theia／组合为959／968次。额外预测头也参与原global clip，属于系统差异。不能用clip比例推断AdamW实际步长比例，或把它断言为clean差异原因。

图中训练loss含不同窗口、噪声和增强，曲线100-update均值只辅助展示，4000原始点保留在training_raw.csv。视频无有效未来时保持缺失值，未填0。语义cosine loss和memory MSE定义不同，不作跨教师排名。

新模型闭环评测尚未运行，成功率unavailable。正式v3和140预留未触碰。

![Validation losses](/path/to/shared/assets/cosmos_visual_alignment/figures/v18_current_theia/actual_01000/validation_losses.png)

![Training losses](/path/to/shared/assets/cosmos_visual_alignment/figures/v18_current_theia/actual_01000/training_losses.png)
