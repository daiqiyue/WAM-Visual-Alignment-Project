# v14 方法、训练与比较边界

本轮是新的“同物理状态背景增强 + 动作读取一致性”实验，不称作原版S-VAM、Robust-WAM或AGRA完整复现。v13已完成的校准实验没有显示大幅OOD收益；本轮不继续扫描其权重，不继承其训练参数。

三组都独立加载同一发布C0。C0见过libero_all；我们的后训练只有LIBERO-10。原Action DiT保留，视频与动作都使用原rank8 LoRA；已有八个轻量残差读取器在三组中完全相同。每组同时更新自己的视频LoRA、动作LoRA和读取器，因此没有把一个未适配的固定动作头混用于不同训练视频模型。

视频输入仍为当前两相机RGB、指令和未来Gaussian latent槽位。一次Cosmos前向提取零起始层[0,4,8,12,15,19,23,27]，并保留原H17。每层读取器是LN2048→Linear128→SiLU→Linear2048；末层初始化为零。第l个动作cross block读取H17 + adapter_l(H_l)，初始化时精确等于原H17接口。原Action DiT的8个cross块与8个self块、状态token和动作PE0–7不变。该结构是已有C0兼容改编，不是新随机动作头。

| 设置 | 当前图像增强 | 额外对齐 |
|---|---|---|
| native_photometric | 新原生clean图像上的原v8亮度、对比度、颜色及噪声 | 无 |
| native_background_aug | 同状态程序化桌面纹理，再加相同v8增强 | 无 |
| native_background_readout | 与上一组完全相同 | 原v12动作读取relative MSE，权重0.1 |

对齐读取原Action DiT cross-attention更新：输出投影和原dropout之后、residual相加/FF之前。只取末尾8个action tokens，排除原state token。干净分支的更新detach后作为目标；增强分支与它使用相同future初始噪声、同noisy-action输入、同FM时间。它是随学生变化的clean目标，不是冻结DINO/Theia，也不是完整生成未来视频的S-VAM目标。

每次优化：0.5 clean action FM + 0.5对应增强的action FM + 原clean video FM；只有第三组再加0.1 readout relative MSE。其他两组可记录相同类型的无权重readout误差，优化权重严格为零。原视频目标保留，仅在所有future frames有效时计算；真实未来RGB没有进入动作条件前向。梯度必须到达实际H17、视频LoRA和动作LoRA，GPU smoke会记录实测；未运行的检查不能算通过。

数据保留原308训练/71验证示范划分。全部379示范经唯一raw动作序列对应和固定pre-action时间核验；未能归入原划分的额外raw示范不使用。固定2000更新复用旧v8的采样序列，共1987独立训练窗口，覆盖全部308训练示范；验证是原固定20窗口/10独立episode子集，不能称作全部71验证示范。

两条件图像都从相同raw物理状态重新生成。直接取真实OffScreenRenderEnv观察，保持其四元数、场景状态后处理和原策略图像方向；每episode独立进程。程序化checker、stripes、smooth-noise只改变支撑表面纹理字节，不取LIBERO-Plus资产。每个当前窗口检查物理/相机/proprio相等及纹理恢复后的RGB精确复原。纹理可改变反射颜色，不能声称所有前景像素不变。真实future RGB位置仍为[2,4,6,8]，action位置0–7、原归一化和tail mask不变。

这是新的原生pre-action渲染数据域，未证明它与旧LeRobot RGB/proprio相同。旧裸渲染器的四元数/后处理、动态纹理API和跨场景GL问题全部在新策略训练之前发现，失败代码、图像和作业记录保留。修正只作用于新数据生成，不覆盖旧模型，也不算额外alignment贡献。

比较时，第二组减第一组检验新数据域内的背景增强效果；第三组减第二组检验同数据下额外alignment。旧LeRobot域模型仅作历史参考。三组固定seed0、每组2000更新、相同初始化和主要动作架构，保留500/1000/2000 checkpoint，预先锁定2000终点。验证对每个模型同时测clean、photometric、background三个相同输入条件；不同组自己的训练增强loss不能混为同一条件直接比较。

推理只运行原视频/动作模型和已有多层读取器，无视觉教师、辅助hook或新渲染器。固定40例旧开发集是10clean和各10光照/背景/传感器扰动；全部三模型完成后最多120条新rollout。相同起点和随机数规则配对，不声称整条轨迹状态相同。真实520步失败保留；基础设施错误单独记。单seed暴露开发结果不是正式测试，也不是完整LIBERO-Plus。

落地代码：data.py、objective.py、driver.py；training_plan.json和evaluation/protocol.json为冻结入口。已完成缓存：318示范、2007窗口、9574个clean状态帧、1,688,854,445字节。缓存4个H100作业合计4704GPU秒，CPU终审62秒；这是共享数据生成成本，不能重复计作每个模型的训练时间。模型训练、推理延迟和闭环成绩仍以实际日志为准。
