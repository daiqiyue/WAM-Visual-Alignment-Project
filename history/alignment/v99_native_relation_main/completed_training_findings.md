# 原生视频关系对齐：三组固定5000训练已完成

三个独立C0模型均真实训练5000更新，GPU正常退出；CPU7168948已COMPLETED0:0/8秒，核对所有源码、压缩/未压缩checkpoint哈希、完整FP32参数/AdamW/RNG和物理动作恢复、共同初始化、完整数据覆盖均通过。旧无对齐模型未复用（精确检查不通过），所以本轮无对齐也是新训练。

三组各覆盖308个clean LIBERO10训练episodes、4877不同窗口，episode-level验证71条示范隔离。每窗口4次FM噪声不算4条独立示范。发布C0见过libero_all，不把后训练validation称对发布模型完全未见。共15000所选优化器更新，原资源调整放弃的218更新不混入模型步数。

## 训练实现和比较

保留原生H17的784-token memory和原八个多层残差读取器，动作DiT基座冻结，仅Q/V LoRA；video LoRA和桥接模块可更新。不是完整随机actionhead训练，也不是失败32-token接口续训。三组共同C0、seed0、采样、数据、LR1e-5、AdamW、原动作/视频FM目标和可训练参数相同。

none无视觉loss；current用冻结V-JEPA2当前教师关系监督学生current↔future；future改为真实当前↔近未来[2,4,6,8]教师关系。lambda同为0.00761440098。真实未来只进入loss，策略条件仍是当前观察和未来噪声；老师和loss模块无在线成本。共同lambda不保证每一步参数梯度强度相同。

新固定K空间候选v103只有零更新可行性通过，未训练，不列入本轮三模型成绩。

## 完整同142窗口/71episodes验证

| 条件 | Action FM：0→5000 | 自己的辅助KL：0→5000 | 共同真实未来KL：外部/腕部（5000） |
|---|---:|---:|---:|
| none | 0.004338924 → 0.004297896 | not used | 3.581367 / 2.900653 |
| current | 0.004338924 → 0.004594138 | 4.154870 → 3.862299 | 3.279394 / 2.684664 |
| future | 0.004338924 → 0.004516961 | 3.245923 → 3.017455 | 3.318359 / 2.716552 |

两个辅助目标在自己验证指标上各改善约7.04%，短20曲线仍缓慢改善，未见充分的平台证据；不能横比不同目标的绝对KL数值。动作FM相对共同初始变化约-0.95%/+5.88%/+4.10%。没有旧32接口那样的大幅离线崩落，但这还不是clean成功率。

共同真实未来KL上，current低于future约0.03896（外部）/0.03189（腕部），两个视角各142/142窗口如此；future的actionFM则比current小，105/142窗口更低。只是同预算离线读出，不能将窗口当独立示范、不能据此选有利指标或宣布控制胜负。

重复学生当前和重复教师当前的关系参照仍更低；教师重复当前有额外历史输入，非同成本在线策略。现在没有证据证明未来监督优于当前监督的控制效果，也不能据loss下降宣布未来学习充分或OOD鲁棒性提高。

## 曲线与原始证据

CPU7169765已COMPLETED0:0/21秒，实际导出全部15000训练记录、33个同20验证点和9个完整142验证点。PNG已由AI查看，不是人类审阅。原始点/反弹保留；均线每100条可用loss记录，缺视频loss不插补，future无效窗口aux0表示屏蔽监督。短20和完整142范围分开，不用平滑曲线证明收敛。

[训练PNG](/path/to/shared/assets/cosmos_visual_alignment/v99_native_relation_main/learning_snapshots/CPU_7169765/training.png) · [训练PDF](/path/to/shared/assets/cosmos_visual_alignment/v99_native_relation_main/learning_snapshots/CPU_7169765/training.pdf) · [同20验证PNG](/path/to/shared/assets/cosmos_visual_alignment/v99_native_relation_main/learning_snapshots/CPU_7169765/validation20.png) · [同20验证PDF](/path/to/shared/assets/cosmos_visual_alignment/v99_native_relation_main/learning_snapshots/CPU_7169765/validation20.pdf) · [全部训练CSV](/path/to/shared/assets/cosmos_visual_alignment/v99_native_relation_main/learning_snapshots/CPU_7169765/training_raw_points.csv) · [全部同20点](/path/to/shared/assets/cosmos_visual_alignment/v99_native_relation_main/learning_snapshots/CPU_7169765/validation_matched20.csv) · [9个完整142点](/path/to/shared/assets/cosmos_visual_alignment/v99_native_relation_main/learning_snapshots/CPU_7169765/validation_full142_complete.csv) · [配对离线比较](/path/to/shared/assets/cosmos_visual_alignment/v99_native_relation_main/learning_snapshots/CPU_7169765/final_learning_comparison.json)。

## 费用与实际下一步

三所选模型分配GPU小时7.258056；含原未完成future资源前缀共7.629167。这些包括加载/验证/IO等，不是纯优化耗时。不同H100节点的实测耗时不能直接归因于算法开销。教师编码与验证另按真实counter差额拆分，[成本原始记录](completed_training_accounting.json)。

当前先执行原定60条clean开发rollout（GPU7169112三分片，每模型20），必须先完成fresh Shared容量CPU7169111及严格GPU部署/renderer检查。clean没有完成时成功率保持空，OOD未提交；审阅clean后再运行预锁360视觉OOD。测试仅已暴露LIBERO10/Long开发子集，不是完整Plus或未见final，不改旧v3正式3278表。

不因辅助曲线继续下降自动续训，不启动v103训练或另一个候选；先拿这三组完整控制结果，整体OOD接近clean目标仍未达成。
