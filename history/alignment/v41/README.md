# v41：同40张clean图的更强离线定位器

GroundingDINO Tiny在v40固定40图有明显错框，不能直接用于对象对齐训练。本阶段只换本地Qwen3-VL-8B-Instruct定位系统，在同40张训练图、同任务名词上检查所有原始输出，逐图核对RGB SHA；不用Plus图像，也不训练策略。

本地BF16/SDPA确定性生成，384输出token上限、无采样，bbox统一0..1000。官方固定版本0c351dd01ed87e9c1b53cbc748cba10e6187ff3b，选择性资产约17.55GB，LFS/Git哈希核对；不执行远程代码，不覆盖环境，不调用外部推理API。图像和模型资产均在共享，代码/小日志personal，目录整体400GB。

这是定位系统比较，生成式模型使用自己的输出格式/提示，不能称为只更换检测权重的一因素因果实验。Theia特征教师、Cosmos/动作head、学习率和loss没有变化；对象策略还未训练。所有解析错误与空输出保留，非空率/JSON合格率不等于检测准确率，不冒充人类GT审阅。

[官方模型](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) · [官方定位示例](https://github.com/QwenLM/Qwen3-VL/blob/main/cookbooks/2d_grounding.ipynb) · [固定40图协议](probe_plan.json) · [状态](STATUS.md)
