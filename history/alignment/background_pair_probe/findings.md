# 背景成对图像：已生成，物理配对及原生图像方向验证通过

原先raw state与现有LeRobot观察/RGB的精确对应没有通过，旧负结果保持。这里采用另一条明确不同的路径：两张图片都从同一个raw状态重新渲染，一张原桌面、一张固定程序纹理；不把重渲染图像冒充原LeRobot RGB的逐像素对应。

固定一个已由动作序列确认属于训练划分的episode6/rawdemo1，在原先已锁的69/139/208三个时刻、两相机生成12张RGB。只改table_visual所使用的纹理内存，源材质文件、几何、动力学参数不变。所有qpos/qvel/body/site/camera数组、时间和两条件分割完全一致，无物理积分、无动作策略、无新增rollout、无神经网络训练。

GPU6887283已COMPLETED/0:0/18秒。RGB明显变化，外部相机变化主要限于桌面；腕部139/208帧存在少量超出桌面mask膨胀2像素的变化（586、475像素）。仅纹理资产改变不等于所有前景像素严格不变，可能涉及渲染边界/反射等，未作因果定位。全部例子保留，不筛选好看案例。

进一步实际运行相同状态的robosuite原生MjSim/MjRenderContextOffscreen，按现有两个rollout evaluator的raw[::-1,::-1]生成策略方向图像；GPU6887379已COMPLETED/0:0/25秒。12/12图像全部与首probe的水平翻转逐像素完全一致。原生当前proprio的8维也在纹理条件间完全相同。这只确定新渲染器到现有图像输入方向的映射，不是发现或修复旧策略的翻转错误。

原始LeRobot RGB对应仍为unverified；完整OffScreenEnv观察对象的等价未测。本次仅一个训练episode，不是跨任务数据覆盖或新控制成功率，也不构成策略训练准入。若使用这类数据，需要扩大raw示范到原308训练episode划分的严格身份映射，排除验证/未知demo，核对动作时序/夹爪编码/未来监督接口，并为额外合成数据本身提供匹配训练对照。

下一条可执行工作是利用已缓存首任务全部50个raw动作序列，匹配该任务所有现有训练/验证episode，形成不混入验证轨迹的raw-demo资格清单。只用动作映射决定数据身份，不把它扩大成RGB/本体状态精确对应。当前v13训练、模型结构、loss、数据及固定评测协议完全不改。

两项诊断共43实际分配GPU秒，单列于v13模型训练/评测之外，不重置旧费用。图像/纹理/XML在team assets的data_provenance/background_pair_probe_20261108下；代码和本报告在personal。无公开上传，无人类审阅或全benchmark收益声明。证据：evidence/result.json、evidence/native_result.json与两个真实Slurm记录。
