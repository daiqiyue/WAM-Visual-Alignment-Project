# 既有开发失败重叠：复用结果分析

核验12个模型的480个旧model-case记录，40个不同案例；其中40个案例在12模型间的真实物理起点和初始图像/proprio/instruction完全一致，0个不一致案例被排除出联合重叠分析。没有新增GPU或rollout。

纳入规则在联合分析前固定：v7/v8/v9/v10/v11/v14全部已完成seed0、2000步模型。不同数据域、增强和教师之间不能用这个表作单因素因果比较。v15还未完成，不纳入旧结果标签。

| 类别 | 已验证配对案例 | 12模型均失败 | 12模型均成功 | 标签有分歧 |
|---|---:|---|---|---|
| Clean | 10 |  | clean_case000, clean_case001, clean_case002, clean_case003, clean_case004, clean_case005, clean_case007, clean_case008 | clean_case006, clean_case009 |
| Light Conditions | 10 | plus_case027 | plus_case000, plus_case003, plus_case006, plus_case009, plus_case012, plus_case021, plus_case024 | plus_case015, plus_case018 |
| Background Textures | 10 | plus_case019, plus_case022, plus_case028 | plus_case004, plus_case016 | plus_case001, plus_case007, plus_case010, plus_case013, plus_case025 |
| Sensor Noise | 10 | plus_case002, plus_case014, plus_case020, plus_case023, plus_case029 | plus_case008, plus_case017 | plus_case005, plus_case011, plus_case026 |
| OOD | 30 | plus_case002, plus_case014, plus_case019, plus_case020, plus_case022, plus_case023, plus_case027, plus_case028, plus_case029 | plus_case000, plus_case003, plus_case004, plus_case006, plus_case008, plus_case009, plus_case012, plus_case016, plus_case017, plus_case021, plus_case024 | plus_case001, plus_case005, plus_case007, plus_case010, plus_case011, plus_case013, plus_case015, plus_case018, plus_case025, plus_case026 |

共同失败不证明任务或扰动不可能完成；其他模型曾成功也不等于已经训练出一个能自动选对策略的模型。这是已经暴露的单seed开发诊断，不是新正式测试或完整LIBERO-Plus，也没有新增人类录像审阅。

图表目录：/path/to/shared/assets/cosmos_visual_alignment/figures/v15_prior_failure_overlap/fixed_attempt0。paired_success_matrix.csv给出每个模型的原始逐案例标签，all_reused_by_case.csv保留原始metadata和视频来源。
