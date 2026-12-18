# v15完整开发结果：四组对照

新增40条已全部终审，旧120条只读复用；160个model-case记录、40个不同起点。全部模型独立C0、seed0、固定2000终点。发布C0见过libero_all，后训练仅LIBERO-10。

| 设置 | Clean | OOD | 光照 | 背景 | 传感器 |
|---|---:|---:|---:|---:|---:|
| native_photometric | 10/10 (100.0%) | 19/30 (63.3%) | 9/10 (90.0%) | 6/10 (60.0%) | 4/10 (40.0%) |
| native_photometric_readout | 9/10 (90.0%) | 17/30 (56.7%) | 8/10 (80.0%) | 6/10 (60.0%) | 3/10 (30.0%) |
| native_background_aug | 9/10 (90.0%) | 18/30 (60.0%) | 9/10 (90.0%) | 5/10 (50.0%) | 4/10 (40.0%) |
| native_background_readout | 9/10 (90.0%) | 17/30 (56.7%) | 9/10 (90.0%) | 5/10 (50.0%) | 3/10 (30.0%) |

主要对比是新增光度读取对齐减匹配光度基线，OOD差-6.67个百分点；该固定开发子集的任务bootstrap描述区间为[-20.0, 10.0]个百分点。

配对收益案例：['plus_case013', 'plus_case026']；配对损失案例：['plus_case005', 'plus_case008', 'plus_case016', 'plus_case018']。真实520步失败均保留，不为改善结果重跑。

预先固定的9个历史共同失败中，新模型成功0/9：[]；其余仍失败：['plus_case002', 'plus_case014', 'plus_case019', 'plus_case020', 'plus_case022', 'plus_case023', 'plus_case027', 'plus_case028', 'plus_case029']。此子组不替代原30个OOD分母。

上述区间只描述这批已暴露案例和一个训练seed，不覆盖训练seed、方法筛选或未见扰动的不确定性。更小的clean−OOD差也可能来自clean下降；必须与完整成功数、配对增损一起解释。loss、读取相似度或动作变化不能代替控制收益。

这轮不是完整LIBERO-Plus或新正式测试。尚不能据此把整个近clean OOD目标标成完成；下一步选择应依据完整结果和既有机制证据，不追求获得正结果。

图表：/path/to/shared/assets/cosmos_visual_alignment/figures/v15_completed_development/fixed_attempt0/clean_OOD_success.png（图中仅百分比；原始分子分母在本表和CSV保留）。原始逐案例、视频路径与配对关系在evaluation/by_case.csv和paired_cases.csv。
