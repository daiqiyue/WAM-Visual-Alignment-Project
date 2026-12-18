# v16覆盖证据与下一组固定对照

CPU6891582已COMPLETED303秒：20验证窗口/10独立验证episode，五族×四编号，共400组实际图像比较。20重复检查一致、NumPy RNG恢复、原图与腕部输入不变。所有固定编号2/5/8/10示例图已由AI查看，人类审阅0，无GPU/训练/新增rollout。

观察与源码一致：motion/gaussian/zoom/glass的实现和参数范围有差异，官方fog是多尺度分形云雾，旧v9是平滑白色haze近似。旧v9外部相机范围本来正确。这些都是原先明示的近似，不把它们改称已定位的训练bug。严重度编号不是跨实现的校准单位，低档也不保证官方更强。

像素RMS不能直接排名信息量：例如编号10的fog，官方RMS约0.290、旧近似约0.303，官方仍呈现明显不同的云雾纹理；边缘能量也会被雾纹理增加。该检查只证明输入族覆盖并不等价，不证明更忠实增强一定改善控制。

本次固定下一组为native_official_aug与native_official_memory：都独立C0、seed0、相同5000更新预算、相同原生数据/窗口顺序、相同50%旧光度+50%官方光学混合输入、相同原动作/视频FM。只在后者加lambda0.1的既有eight-actor-memory相对MSE，不增加外部视觉教师，目标为同模型clean分支stop-gradient memory。原动作头/视频和动作rank8LoRA/八个reader/学习率/归一化/时间与future接口均保留。

这是既有memory consistency在新数据配方下的匹配对照，不称新论文方法或原论文完整复现。5k与过去2k历史成绩的差包含预算/数据配方，不能把跨轮差都归于单loss或官方算子。主因果比较只在新两组相同5k预算内。

5000访问仍只有1987个不同真实窗口、308训练episode，重复窗口用新噪声/增强，不当作5000独立示范。原308/71划分和20验证窗口/10验证episode不改。checkpoint最终固定5000，保存中间曲线；5k只是试验预算，不保证收敛或正结果，也不自动扩到10k/20k。

真实状态：配对当前图像缓存CPU6892032/33/34/35已提交并观测RUNNING，5021记录含5000训练访问+1回滚恢复probe+20独立验证optical输入。缓存终审CPU6892036依赖实际四组结束。新模型训练/评测代码与完整执行source manifest尚待实现，GPU训练未提交，实际新更新0、rollout0。

若后续训练采用这些官方族，则它们是已知增强族，不能宣称未见扰动族泛化。评测仍是旧40开发案例，不动v3/v4正式或新reserved清单；仅在单seed实验有真实依据后才考虑后续正式对照。

来源：coverage_completed/summary.json与CSV，training_scope_plan.json，cache_plan.json和cache_jobs/jobs.json。

后续实际更新：四个缓存CPU全部COMPLETED（519/483/483/483秒），终审6892036完成26秒并通过。实际5021图像、50个family×severity组合覆盖、308训练episode/10独立验证episode无交集；见cache_quality_completed.json。新GPU模型尚未运行。
