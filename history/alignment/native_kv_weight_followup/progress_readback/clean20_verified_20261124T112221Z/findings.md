# 固定clean20已审核，原OOD评测继续

| 设置 | Clean成功率 |
|---|---:|
| 同预算无新增K/V对齐 | 100% (20/20) |
| K/V权重0.001 | 100% (20/20) |
| K/V权重0.01 | 95% (19/20) |

新GPU7281258实际COMPLETED0:0，867秒；20例逐条审核、checkpoint和protocol核对通过。唯一新失败clean_t05_i08；保留原始结果，不为改善成绩重跑。单seed20例开发集不能支持普遍显著性或因果归因。

原OOD_GPU7281640在短暂MaxGRESRunMinsPerUser等待后已实际RUNNING，COE/ece/H100，调度和方法未改。剩余固定120例旧LIBERO-Plus10/Long视觉扰动开发子集，尚无已审核OOD成绩。

[逐行结果、输入SHA与实际作业状态](summary.json)。
