# 同任务两次共同光照退化的物理阶段

固定任务 03 的四个光照病例，覆盖两种初始化和两种变体。复用已验收的原始 10k、纯模板、同预算原生 15k 和对齐 15k 实际执行命令。从记录的同物理起点用无渲染的基准场景重放，核对实际终止、接触和任务谓词。检查既包括退化案例，也包括同任务未退化案例。重放不调用策略，不使用 Plus 训练数据，不新增计分或共享文件。[固定四病例与源文件](plan.json) · [调度回执](submission.txt)

四项 CPU 正常结束，16 条执行均通过物理起点和终止核对。两种光照的初始化 08 上，四种策略都在第 131–138 步完成把黑碗放进抽屉。原始 10k 和匹配原生 15k 随后都关闭抽屉；两种候选到 520 步均未关闭。早期双指接触也近似相同（79–81 步）。初始化 07 的四条对照显示其中一个光照下原生 15k 同样在关闭阶段失败，两个候选均成功。当前证据定位到放置之后的抽屉操作阶段，对具体控制误差原因仍开放。[独立回放核验](verified.json)

原始 clean 划分中，黑碗／底抽屉和黄白杯／微波炉任务的终点都明确要求关闭，各有 28 条训练示范，可用的独立验证分别是 7 条和 6 条。此前模板的定位目标为物体，没有针对放置后关闭固定装置的阶段标签。[抽屉任务条件](../../phase1/vendor/LIBERO/libero/libero/bddl_files/libero_10/KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it.bddl) · [微波炉任务条件](../../phase1/vendor/LIBERO/libero/libero/bddl_files/libero_10/KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it.bddl) · [原始示范划分](../../dataset_split_v3.json)
