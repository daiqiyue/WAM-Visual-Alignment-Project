# 三seed评测的预先固定配对分析

实际CPU6898729完成4秒，零差异/固定收益/交叉重复索引与手工枚举三类数值检查通过。规则在seed1/2新增控制结果产生前固定（plan.json）。CPU6898730目前依赖原完整训练后调度6896805；只有原240条主审计成功后才提交本分析。当前真实成功率和重采样区间均未生成，不把这项检查当作策略评测完成。

## 固定分析范围

两组原配方、training seeds0/1/2、同40个已暴露开发case，固定5000；旧seed0的80条只读复用，新增160条仍走原GPU/CPU门槛。总240条策略执行来自40个case规格、10个task/init组，不等于240条独立物理初态。物理起点配对复用已有审计；相同起点不表示后续轨迹或不同环境的动力学永远相同。

先列每seed及pooled的success/trials，再保留所有逐case的paired gain/loss。对训练seed和任务两个交叉因素分别有放回抽样，20,000次，固定随机seed20261109，所有方法/类别共用抽样索引。成对分子使用method−control，不把两模型当独立样本。Clean与OOD差距同时保留clean变化和OOD变化两项，不能把clean变差导致的差距缩小当成鲁棒性收益。

独立抽取行/列的思路参考[Owen2007, The pigeonhole bootstrap](https://arxiv.org/abs/0712.1111)。这里只报告2.5/97.5描述性分位数，不据3个training seed保证95%覆盖率，也不宣称普遍显著性。这项分析不自动判定goal达成。

固定旧9共同失败案例只作为已暴露诊断子集，已经包含在240中，不增加主评测分母，不称完整benchmark。逐seed在线延迟与父策略Torch峰值从真实status读取；延迟排除渲染/IPC/模型加载、包含首次prompt，峰值不等于整卡所有进程峰值。

费用使用原model cohort的2smoke＋4训练＋4评测，再单列额外已完成表示诊断GPU6897892的290秒；旧v16的19050秒单独复用，避免重复计费。检查点统计只给这六个保留输出目录的逻辑唯一inode字节（包含optimizer/RNG、hardlink去重），不冒充整个项目或文件系统物理配额。

## 边界与执行

仍是已暴露开发、已知训练扰动家族/强度，不是完整LIBERO-Plus或未见家族泛化。C0见过libero_all，后训练只用LIBERO-10；训练/验证episode独立不证明评测物理状态从未出现在示范或C0。保留140未运行、不用它调参。没有新增GPU、训练或rollout；不改原模型source/协议/5000选择。

入口plan.json、CPU_preflight.json、initial_jobs.json；未来analysis_job.json记录依赖的原主审计。真实全部结果完成后生成summary.json、paired_ranges.csv、case_seed_responses.csv、success_rates.csv、inference_performance.csv及英文百分比图。planned/running/completed以实际Slurm/文件核验，不把排队记成完成。
