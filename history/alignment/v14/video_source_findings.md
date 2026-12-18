# v14录像与CPU源码核对：有限观察，不作因果结论

CPU6889959完成35秒，读取已经完成的20份真实录像，没有新增rollout。固定选择全部2增/3退案例、每类最低ID共同失败及最低ID共同OOD成功，共10案例。选择规则与源码SHA在看图前锁定于monitoring/video_review_plan.json；所有图已由AI查看，human review仍为0。

可见事实：Sensor案例002/005的外部图像明显模糊，011/026有明显雾化，腕部图像相对清晰。官方Plus env_wrapper.py的step/reset均只修改agentview_image。v9旧optical分支也已正确只改external、保持wrist不变，50%另走原v8光度增强。因此不能将v9未获益解释成相机范围写错，也不重复一个所谓“修正相机范围”的相同试验。

clean009与Light027的两模型录像都显示抓起杯子后在微波炉旁长期停留；不能将这些共同失败全归因于OOD视觉扰动。BG001、Sensor005的对齐成功与BG013、Sensor011/026的对齐失败同时保留，表明改变是局部有得有失。BG019两组均失败且轨迹不同。

这些是每条录像自身0/33/67/100%位置的静态图，不是后续相同物理状态，也不足以区分物体误认、接触/抓取、顺序规划或教师表征漂移的原因。没有人工语义失败标签；没有发现可复现的代码错误。不把动作改变、读取MSE下降或少量截图当成鲁棒性收益。

完整A/B/C结果表明程序背景增强本身相对光度基线略差，故下一步只补齐缺少的光度＋相同读取对齐行（v15），不改teacher、head、LR、层或sampler。这比直接增加步数或同时替换多个组件更能区分当前负结果是否依赖背景数据分支。未启动新训练或新正式评测。

索引：evaluation_overlap/video_review_index.md。源码：alignment/vendor/LIBERO-plus/libero/libero/envs/env_wrapper.py（step285起、reset311起），alignment/v9/augmentation.py，alignment/v8/augmentation.py。v3final与保留结果未用于本轮选择。
