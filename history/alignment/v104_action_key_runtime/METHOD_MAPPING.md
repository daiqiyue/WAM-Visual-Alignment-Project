# 当前候选与对照

[完整机制、证据与边界](findings.md)

none 是同结构无对齐基线；current 是教师当前关系对照；future 是教师真实近未来关系的新候选。三者共享原生784-token接口和原action DiT，若运行则各自独立从同一C0开始。新Runtime尚无训练模型。

与v99的rawH17关系loss相比，本候选在动作FM实际8个冻结to_k输出上计算loss，监督路径也覆盖8个实际残差memory。无新视觉教师、动作头、32替换、在线教师或Plus训练输入；采用旧teacher与nominal crop/time mapping。

本轮仅7项CPU契约完成；新Runtime的全C0 GPU、优化器恢复、训练与闭环结果均not run。旧v103 GPU可行性与新CPU集成结果分开记录。
