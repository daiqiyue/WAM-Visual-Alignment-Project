# 原始LIBERO-10状态可用性：实际小范围元数据核查

现有LeRobot训练源已核实的8D机器人观察不包含完整MuJoCo世界状态；此前结论的范围不变。此次检查不同的官方原始来源，未改训练数据/划分，也没有构造新训练或评测样本。

本地官方LIBERO README指向[原始Hugging Face数据](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/tree/main/libero_10)。API固定revision `f13aa24a3da8c43c7225569f28c562979fa0e35a`，目录10个HDF5合计13,730,608,904字节。没有下载整个HDF5或整个目录。

以与任何策略结果无关的字典序规则，选第一个stove/moka任务文件的demo_0。实际HTTP范围读取898,596字节、14次请求，16MiB硬上限；h5py只查询结构，没有读取HDF5数组值、初始化模拟器、导入Torch或运行GPU。

该文件有50个demo；已检查的demo_0包含：

- states：272×47，float64；demo有model_file和init_state属性。
- actions：272×7，float64。
- agentview/eye-in-hand RGB：各272×128×128×3，uint8。
- ee_pos、ee_ori、gripper_states、joint_states及robot_states数据。

本地官方采集脚本把states描述为flattened MuJoCo states，模型XML存于model_file；安装的采集wrapper实际使用sim.get_state().flatten()。这给出了原始完整状态候选来源，不能据此声称所有10个文件已核实，或现有LeRobot窗口已能被精确重放。

尚缺episode身份、no-noop过滤前后帧对应、动作/机器人观察/图像一致性，以及clean模拟器重放验证。尤其不能把raw帧序号直接当作转换后的frame_index，也不能把8D EEF状态当完整世界状态。只在这些映射实测通过后，才可考虑同状态背景/光照重渲染；本次没有启动该实验，不改变当前H17的93源协议。

证据：raw_schema_result.json、provenance.json；API原始目录元数据保存在团队共享assets，由assets/official_libero10_tree.json别名访问。没有公开上传、删除旧数据或增加新教师。
