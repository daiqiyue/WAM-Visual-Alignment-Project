# 已知视觉扰动：新初始化确认案例，尚未执行

UTC 2026-11-18T13:26:36.626135+00:00。CPU清单构建及独立完整性检查完成，0新增训练、0GPU渲染、0策略rollout。此清单不替代未暴露扰动变体的最终确认，也不是完整LIBERO-Plus。

固定LIBERO10/Long的10任务、已知两种光照/背景/传感器变体，每个环境使用原始状态row40/41/42：clean30例、每类OOD60例，共210例/ checkpoint。所有变体沿用已有开发环境身份，明确属于已暴露扰动；仅初始化行在审计的执行/具体计划记录中未使用。发布C0见过libero_all，不能声称这些状态在预训练中未见。

[锁定清单](case_manifest.json)，identity：`a35f79c8f6423607ea5951245facd6fdbb1363412318b2d884d6b021db980e5a`。读取20个官方原始初始化文件，独立重算210个存储向量哈希；与旧0–8以及所选行彼此的maxabs差异均大于1e-8。只证明原始向量完整性，不是模拟器warmup后的物理state哈希。所有post_warmup_canonical_state_sha256为空，没有复用旧row7/8的canonical引用。[独立CPU核验](independent_verification.json)。

历史审计扫描64965份元数据文件、保留10261份相关记录。首次大文件门槛失败的源码/规则保留在[attempt0_failed](attempt0_failed/failure.json)；91.7MB迁移日志146686行已完整流式补查，无初始化案例。两份metadata_reservation_only_not_runnable_final目录枚举所有50可用状态、明确0策略执行/渲染，已单列为目录，不能据此说50状态都已评过；其它真实/具体计划记录继续保守排除。[历史快照](history_inventory.json)与[恢复来源](history_resume.json)保留，没有按成功率筛选。

运行准入仍为false：候选模型/匹配对照/三seed与checkpoint选择先锁定，依据独立validation和暴露开发集；重新检查锁定后新增曝光；在H100/8462Y+执行严格起点配对/缓存counter/RNG与部署验证；检查实际Shared400GB容量和Slurm资源。真实520步失败不为改善成绩重跑，基础设施错误单列。起点与随机规则配对，不声称整条轨迹相同。

没有提交此清单的GPU评测，不将其并入v3正式表或当前420开发案例。后续若需要未暴露变体final，应另外使用既有[Long候选库](../evaluation_reservation_20261115/README.md)锁定协议并核对新增曝光；本文件不作这种未见保证。
