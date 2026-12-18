# v20：真实2000步检查点

已有20验证窗口/10episode的CPU整理，不重算验证、不新增GPU或rollout；原两组2000访问及增强完全配对。5000终点保持预先固定。

| Metric | Moving target | Fixed C0 target | Difference |
|---|---:|---:|---:|
| mean_action_loss | 0.02679364 | 0.02668064 | -0.422% |
| mean_photometric_action_loss | 0.06185943 | 0.06255405 | +1.123% |
| mean_official_optical_action_loss | 0.05611741 | 0.05600380 | -0.202% |
| mean_background_action_loss | 0.32896042 | 0.33479764 | +1.774% |
| mean_video_loss | 0.13251772 | 0.13249560 | -0.017% |
| mean_alignment_loss | 0.07802340 | 0.08087107 | +3.650% |

新固定C0官方光学memory相对MSE 0.08534890，比自身初始下降12.070%。旧基线2000固定C0误差未测，保留unavailable，不由OWN-clean或旧0/1k/5k插值补齐。

两组各2000访问，旧/新分别覆盖308/308episode、1987/1987唯一窗口；2000RNG/模块模式及C0稳定性实测通过。保存checkpoint SHA256: 0e390b5a48b78b8536c71882a2803f411024d83ddd99461f32359dd0165b53ba，此点没有另做恢复，不冒称完整5000终审完成。

这是同一个固定5000训练过程的离线中间点。辅助/动作loss变化不能作为控制收益或收敛证据。原策略新40开发rollout尚未运行；扩展71episode/142窗口的原生缓存虽已完成，但模型评测not run，不混入此20窗口曲线。
