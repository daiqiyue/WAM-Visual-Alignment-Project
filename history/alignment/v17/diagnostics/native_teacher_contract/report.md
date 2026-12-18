# Theia 后续复用：原生RGB与旧教师接口的CPU检查

CPU6897547已完成198秒，30个预先固定窗口（每任务首个训练窗口10个＋原独立20验证窗口）全部通过。没有运行视觉编码器，没有初始化CUDA，没有新增训练或rollout。本检查为未来可能的Theia对照提供输入接口证据，不改变正在运行的v17。

## 真实发现与影响范围

旧v6 PatchTeacher.targets调用`_, frames = data.episode(...)`，与旧v3/v6的`(table, frames)`接口一致；v11实际导入的是这个旧loader。当前v14/v16原生loader的episode返回字典。将旧教师targets直接用于当前loader，CPU真实复现`ValueError: too many values to unpack (expected 2)`，错误在编码器运行前发生。完整错误与哈希在summary.json。

这是后续复用的不兼容，不能归因成旧v11训练出错。当前v16/v17没有外部教师，不调用这个接口，因此不影响已完成的seed0结果或正在训练的seed1/2；不覆盖历史源码/checkpoint/成绩。

## 已实际检查的独立适配器

native_rgb.py的loss_only_teacher_rgb只读取原生clean_RGB，返回当前和首个未来的两个相机原始RGB，shape为[2时间,2视角,256,256,3]。当前RGB与实际CurrentObservation逐像素相同；首未来按原cv2面积缩放、拼接后与实际video FM未来RGB首帧逐像素相同。动作/状态标签不参与提取。

CPU合成坐标检查了全部784个patch位置：index=t*392+row*28+view*14+col；对应外部左14列、腕部右14列，时间不串位。新的候选cache key包含教师、原生render计划、RGB哈希、时间和视角，避免与旧LeRobot同episode/frame名字混用。旧缓存本来也会检查RGB哈希，不声称它会无声接受错图。

这段适配代码位于独立诊断目录，尚未接入训练。原生教师特征提取、真实Theia前向、梯度、保存恢复以及控制收益均未在此测试，保持未运行。

## 保留的时间语义限制

本适配器有意保留旧教师的当前/首未来语义，相当于相对RGB offsets[0,2]。原生未来latent组汇聚[2,4,6,8]，本检查不把单个首未来监督说成覆盖全部未来动态，也没有擅自改变监督目标或模型接口。

## 下一项决定

保持正在运行的三seed、固定5000配方和既定160开发评测不变。先用其完整控制结果判断当前memory自一致性的收益是否可重复；本CPU检查不自动触发Theia新训练。若后续选择同域Theia对照，必须使用独立原生目标缓存、独立C0和实际GPU smoke，不能直接复用旧教师loader/缓存或声称本次已验证其效果。
