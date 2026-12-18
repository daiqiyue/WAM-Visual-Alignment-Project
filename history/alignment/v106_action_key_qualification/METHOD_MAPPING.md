# 同结构资格

none是无对齐baseline，current监督teacher当前关系，future监督teacher近未来关系。三组学生都含当前/未来噪声位置，并在原784memory上读取；对齐作用在8个真实冻结key输出，更新视频LoRA/残差读取器。原actionQ/VLoRA由动作FM更新，视频FM保留。

每组独立C0、相同16保留更新/AdamW/权重/数据/冻结范围；不继承其他方法。仍是资格而非主训练，不称新OOD收益。
