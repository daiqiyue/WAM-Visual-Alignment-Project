# 补充配对分析：结果产生前锁定

本目录只做CPU统计，不修改任何模型、训练或评测源文件，也不追加rollout。

`protocol.json`已经在新模型计分rollout为0时锁定；`CPU_verified.json`是协议和算术检查，不能当成模型评测完成。必须等原冻结分析器确认全部420条后，才运行本目录的`analyze.py`。它要求三组实际20k checkpoint、140共同案例、原分析器成功计数和正负配对列表完全一致。

固定比较current−none、future−none、future−current，分别报告clean、lighting、background、sensor、OOD的原始计数、全部正负配对、逐任务差值和任务聚类bootstrap区间。另列各方法clean−OOD差距。10个任务是聚类单位，不能把同一任务的多次初始化当作独立任务；一个seed和已暴露开发子集的区间不能确认普遍鲁棒性或跨seed稳定性。

既检查future是否优于current，也检查是否优于none：只超过一个退化的current对照，不足以确认未来特征有额外收益。所有正负和无变化案例保留，不挑视频。

CPU契约检查：`CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python alignment/v73_native_evaluation/paired_analysis/analyze.py --check`。

正式补充统计入口（当前not run）：`CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python alignment/v73_native_evaluation/paired_analysis/analyze.py`。GPU作业仍由原v72/v73接续器执行，不另行提交。
