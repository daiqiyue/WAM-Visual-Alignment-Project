# 动作必经 P：同结构两组 10k 已核验

同一 142 个验证窗口，动作 FM 无对齐 0.162477，Theia 0.149107（相对 -8.23%）；按 episode 聚合 50/71 更低、21/71 更高。Theia cosine loss 0.586527。这是拟合证据，不是闭环控制收益。两组后续 15k 已实际运行，固定 20k 后才评测各 40 个开发案例；未按新的 Plus 成绩选 checkpoint。

两组仍独立从共同 C0/同随机 head 与 P 开始，各自恢复自己的 5k，首 16 更新精确复现。308 clean 训练 episodes、9452 个不同窗口；71 独立验证 episodes。teacher 移除而 P 保留的部署门槛已通过。

曲线保留全部训练原始点和实际验证点，训练平滑只辅助展示。已由 AI 查看，无人类审阅声明。

[曲线](learning_at10000/curves.png) · [实际统计](matched10000_review.json) · [无对齐核验](semantic_control_10000_continuation_verified.json) · [Theia 核验](semantic_theia_10000_continuation_verified.json)
