当前调度补充：CPU6917189在任何新rollout前因汇总JSON类型问题被同项目CPU6917398替代；CPU6917397实际8秒通过72组等价检查。原565来源、训练、案例及门槛不改，详情见[analysis revision BUG](/path/to/Conv_AI/alignment/v21/evaluation/post_analysis_revision1/BUG.md)。

# v21 固定闭环开发对照

来源协议 `ac1f874ff32173e4483e33f221e2286d47b44e1745b5f1473b15598e1f9f102f`，565 个固定来源，在任何新v21闭环结果前锁定。训练协议保持280来源不变。

四格比较：原v16 Aug/Memory各40条只读复用；新v21 optical/background Aug/Memory各40条新增，共160条。每个设置10clean、30OOD（光照/背景/传感器各10）；40案例及四个分片与已核验的旧执行完全相同。一个训练seed、10 task-init组合、已暴露开发子集，不是完整LIBERO-Plus或新正式测试。

- CPU6917188已COMPLETED20秒并通过：原生body仅复用既有layout/seed/shard适配，Policy/run_trial/renderer/RNG代码不改；旧80条完整artifact与40组配对通过；此前真实40案例render顺序证明只读复用。
- CPU6917189等待两组完整5,000的真实CPU6916209/6916211终审后，才绑定两个固定checkpoint并提交八个H100作业，每个10条。当前不把条件等待算作评测完成。
- 严格使用原checkpoint恢复，含完整initialization字典、v6来源与全部336可训练张量/dtype。执行不含额外teacher、projector、训练增强或新动作头。
- 同起点/首输入与预先RNG规则配对；后续策略动作造成物理轨迹自然分歧。counter/cache/RNG逐trial重置。真实520步失败保留，不为改善分数重跑。
- 固定5,000，不以20/142验证或新开发成绩挑checkpoint。三项主要比较及全部逐案例增损、动作首chunk差别、描述性task区间和2x2交互均保留。
- Memory优先复核门槛来自训练协议：相对新Aug净OOD≥2且≥2净正任务；相对原Memory净OOD≥3且≥2净正任务，两项均要求clean不退。两项都通过仅获得额外seed优先，不自动续训，不等于显著性或目标完成。
- 计费含一个smoke一次＋两full5000＋八闭环GPU；142端点另账；旧v16不重复计。QOS/实际资源限制仍生效。

实际状态看 [conditional_jobs.json](/path/to/Conv_AI/alignment/v21/evaluation/conditional_jobs.json)；后续 [jobs.json](/path/to/Conv_AI/alignment/v21/evaluation/jobs.json) 与summary.json只能在真实阶段完成后生成。v3final和140预留不运行。
