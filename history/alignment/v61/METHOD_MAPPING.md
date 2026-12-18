# 实现与未核实边界

原Theia机器人下游使用encoder patch。现有实验有意采用该接口，并不是漏载translator。本候选额外复用已发布CLIP translator，探索任务相关的空间读出；不能称Theia论文原方法的完整复现。

1. 官方feature提取返回CLIP最后一层、去CLS的1024维patch，未经过视觉post-LN/visual_projection。这里显式增加这两步以进入文字共享空间；其空间定位有效性必须实测。
2. 官方normalize_feature除以名为var的文件值，加载时先转BF16，代码将它用作std。本候选按该代码逆变换，不自行猜sqrt。统计来自固定官方Git revision；checkpoint配置未内嵌完整原始训练统计来源，不能扩写成独立验证了历史训练过程。
3. 固定旧CLIP checkpoint保存position_ids常量；当前库将其注册为非持久buffer。先逐值核对，再只排除该常量，全部学习参数严格载入。保留原config的legacy EOS=2，并实测其argmax/EOT池化与输出相同；不擅自改预训练配置。
4. 只使用clean当前RGB和原指令；无未来状态、真实未来画面、Plus输入、模拟器标定或物体标签。Theia cache的RGB SHA、身份、shape/dtype逐项校验，不新编码、不写回旧cache。
5. CPU读出不等于策略梯度/效果。当前没有动作模块、LoRA或其他策略训练；若未来进入策略实验，还必须确认原native读取路径、匹配uniform对照、梯度与推理精度。

官方依据：[Theia仓库](https://github.com/rai-opensource/theia)、本目录foundation_audit下固定revision的CLIP提取与dataset标准化源码。所有旧方法和结果保留。
