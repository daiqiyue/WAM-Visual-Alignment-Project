# v20：真实1000步曲线与有限结论

CPU6912524实际COMPLETED26秒，只读取已有训练/验证记录；2000行原始训练点（1000旧＋1000新）、0/500/1000三次共同验证的20窗口/10episode；两张图已实际AI查看，人类0。不额外运行验证、GPU或rollout。

| Metric | Moving target | Fixed C0 target | Difference |
|---|---:|---:|---:|
| Clean action FM | 0.02996111 | 0.02997629 | +0.051% |
| Official optical action FM | 0.06514730 | 0.06502209 | -0.192% |
| Background action FM | 0.42854640 | 0.42690288 | -0.384% |
| Video FM | 0.16408464 | 0.16409850 | +0.008% |
| OWN-clean memory relative MSE | 0.09098210 | 0.09128059 | +0.328% |

固定C0官方光学memory相对MSE：旧实测1000=0.09155178，新1000=0.09184063；新比旧高0.315%。新从初始0.09706458下降5.382%，500→1000下降4.120%。旧500没有实际固定C0测量，仍为unavailable；图中旧0→1000线段不代表500被测。

两组共享的动作/视频目标都有持续早期验证进展，但几乎重叠，没有明确新方法分离；固定C0目标本身下降，不等于相对基线学得更好，更不等于控制提升。仅三个早期点不能判断5000终点是否收敛/平台化。

两组各1000动作更新/964有效视频更新、308训练episode/999唯一窗口；global norm>1新104/旧106，不能归因为AdamW有效步长或控制收益的单一原因。

1000 checkpoint SHA256: 3fa99cb434122b94d3b0dabee7b04f6a89a944211f99b2facf68034def0c6c55；已保留、哈希计算完成，未声称此点独立恢复已测试。RNG/模块模式恢复与固定C0两RAM锚点实测通过。

![Validation curves](/path/to/shared/assets/cosmos_visual_alignment/figures/v20_fixed_C0_target/learning1000_CPU_6912524/validation_losses.png)

![Training raw points and means](/path/to/shared/assets/cosmos_visual_alignment/figures/v20_fixed_C0_target/learning1000_CPU_6912524/training_losses.png)

Three early validation points,20 windows/10 episodes. Both settings improve during shared training; small differences do not establish superiority, convergence or OOD benefit. Fixed-C0 metric is comparable here because the old1000 point is an actual prior read-only diagnosis, not interpolated. Raw training targets differ.

决定：维持已预先固定的独立C0→5000训练，不由中间差异挑checkpoint或改权重。当前GPU6911229仍运行；终点完整恢复和40新增旧开发案例评测尚未完成，新的成功率为空，目标未达。原Memory40结果复用，v3final/140预留不运行。
