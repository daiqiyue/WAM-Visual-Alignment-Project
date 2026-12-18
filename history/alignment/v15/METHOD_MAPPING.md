# v15方法映射与真实结果

新增native_photometric_readout与已完成native_photometric只差auxiliary relative-MSE权重0→0.1。两者独立从同一发布C0与seed0开始，保持原生动作DiT、视频/动作rank8 LoRA及八个既有残差depth readers。原始H17加多层特征路由保留，336张量训练。输入是当前双相机RGB＋未来Gaussian位置，future tokens真实存在，GT未来RGB只用于原视频FM。

原生动作cross-attention八个更新输出、末8动作位置用于clean/aug读出一致性；clean目标detach但随student移动。相同action noisy input/time、future initial noise、PE0–7，直接辅助梯度到原动作和视频LoRA。主要目标仍.5clean actionFM+.5photometric actionFM+1.0clean videoFM；无外部教师/projector，无在线额外encoder/auxiliary hooks。

实际数据：新原生pre-action RGB/proprio、原308/71 episode划分；2000访问、1987唯一窗口、308训练episode。验证固定20窗口/10独立验证episode，其余61验证episode未用于训练。不声称与旧LeRobot RGB/proprio相等。C0先验libero_all，后训练仅LIBERO-10。

实际正确性：C0六项验证和首步loss与无对齐基线一致；独立full前16步精确重放smoke；全loss/参数/optimizer恢复与四步native动作重复通过；all336模型张量精确加载；所有新40和旧120的metadata、初始physics/input、counter/cache/RNG/actions均完成终审。500/1000/2000 checkpoints和旧源码保持。

结果clean9/10、OOD17/30，相对匹配基线10/10、19/30无净收益；光度和背景动作验证FM降低15.91%/10.80%并未转化为控制提升。移动目标误差不是统一教师精度。四格交互只是两个负效果之差，不能称正向收益。

全部为单seed已暴露开发子集，不混入v3正式表或宣称完整benchmark。noise50跨clean/OOD腕部hash差异保留为未定位观察；不据此改接口，不复活v9双相机污染解释。下一CPU覆盖核验只检查v9近似与官方算子/严重度差异；原v9外部相机范围本来正确。
