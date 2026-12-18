# 剩余60例：RGB启动错误、诊断与严格恢复

三个原分片future/shard5（7166745）、none/shard6（7166746）、current/shard6（7166747）均在加载模型前被canonical RGB断言拦截：0策略动作、0有效rollout、无budget租约。三项均分配node012-8物理GPU4；物理state/proprio/指令精确，两个相机RGB不一致。原代码、状态和日志已复制到failed_GPU_*，原reset NPZ仍保留。临时排除节点是资源资格处置，不是证明硬件故障。

## 已执行诊断

实际查看保留图像及8倍绝对差图，差异主要集中在篮子的反光区域，另有少量机器人像素；不能单凭图片断言OpenGL或GPU损坏。

GPU7167865请求同节点两块已分配H100，实际分到GPU2/3（未覆盖此前GPU4），两次新进程/设备、两个clean任务各两次重置，共16次无策略重置；全部五项canonical字段精确。25项model数组（含纹理、mesh、材质、灯光、相机）及10项动态数组的hash在同任务各8重置间一致，每相机3次静态重渲染也稳定。物理状态不因render改变。

原NV设备绑定映射遵循[Khronos EGL_NV_device_cuda](https://registry.khronos.org/EGL/extensions/NV/EGL_NV_device_cuda.txt)，本次另记录实际CUDA UUID/PCI与GL厂商、renderer、版本。GL为NVIDIA H100、615.71.09；没有改评分流程的绑定或渲染配置。失败设备4没有被分配，故本次不能证明其问题已复现或修复。原始16份重置记录、图像、数值摘要及[CPU读回](probe_CPU_readback.json)保留。

该诊断分配131秒×2GPU=262 GPU秒=0.07278小时，未加载策略、未训练、未新增计分rollout。诊断与已完成模型成绩分开。

## 汇总拒绝缺失结果，随后只恢复原60例

原主数组所有18项已terminal，两个早先恢复项也已COMPLETED。原汇总CPU7166858已真实FAILED1:0/13秒，原因仅为本次3个20例缺口；在失败gate之前没有发布420成绩。尝试查询取消时旧handle已超过Slurm保留时间，因此取消没有发生；实际终态由sacct重新确认，错误回执在recovery_jobs.json。

CPU7167923已经独立核验360条有效记录=60clean+300OOD，每模型目前100个已核验OOD，但future缺失中间分片，none/current缺末分片，不能凭相同分母发表部分矩阵总体对比。

新恢复数组7167920（indices14–16%3）仅补future/shard5、none/shard6、current/shard6的60个原定案例；没有重复任何有效策略失败。排除3个先前出现RGB不一致的节点，每次allocation仍执行原四次strict重置、5000真实checkpoint部署、IPC和每trial输入/物理状态/RNG检查。所有原模型、案例、归一化、采样、精度和科学代码保持原冻结版本。

当前三项实际RUNNING，均已通过新allocation的四次canonical重置和真实5000部署检查；最新仍处于首例启动/执行，不能把启动等同60例完成。GPU原始ID分别future5=7167922、none6=7167926、current6=7167920。原来的failed状态副本保留，活动status被新尝试覆盖后仍可逐条追溯。

新CPU7167921只等待新恢复数组terminal，再执行原冻结420审计；若任何有效结果缺失，仍失败而不生成完整表格。完整统计、配对及task-bootstrap规则不改，v3正式结果不改。本轮没有增加训练步数，没有修改teacher、动作头或对齐结构。

待后续：完成最后60例，独立全量核验后发布完整新开发表。最终GPU成本需在原allocation_accounting之外增加新数组7167920及本次诊断262 GPU秒，分别列出，不能把缺失的旧成本记录当完整总费用。
