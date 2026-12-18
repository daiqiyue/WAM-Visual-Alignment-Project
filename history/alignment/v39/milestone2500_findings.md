# 动作可见通道：2500步中期实测

同71 episodes/142验证窗：结构控制FM=0.306012，Theia=0.308831（+0.92%），Theia较低25/71、较高46/71。辅助cosine loss=0.651318。

两组前2500次实际训练窗口序列完全一致，已访问308个episodes、2477个不同窗口。主5000仍在训练，这只是中期验证；不能称OOD收益或平台。保持原配置等待5k审阅，不以旧Plus结果调参。

[原始统计](milestone2500.json) · [全部71episode配对](milestone2500_paired_episodes.csv)
