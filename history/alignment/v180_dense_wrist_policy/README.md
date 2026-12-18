# Train the native policy with full-grid wrist localization

The paired clean diagnostic searched all 196 native current wrist cells using an external query. Geometry and fitted visual appearance improved one-cell localization from 214/466 to 284/466. This branch supervises the original first action-reader representation with the same dense score and the original clean wrist position. The external query is detached. The distribution over native grid cells and the true centre are used only for training loss. Direct gradient goes to the current wrist, while the shared video LoRA remains trainable and full native memory stays in policy execution. No evaluation view, rendered training image, altered scene or privileged geometry enters the policy at deployment.

Reuse the same verified clean 5k initialization, AdamW, RNG and exact 5,000 action/video windows as the native 10k control. The original sequence covers all 308 clean training demonstrations. One out of four updates reads a paired camera label, with 1,250 auxiliary slots covering the 179 qualified training episodes. Preserve the validated position prior and appearance transform from v179 with no validation fitting. The CPU smoke passed the geometry interface, fixed schedule, labelled-edge input and actual auxiliary gradient scope.

Independent true video-gradient audit `7204186` gates capacity admission `7204282`. Once the actual 400 GB capacity check passes, the training controller can submit one H100 for the full continuation. The matched 10k control and candidate at 7.5k and 10k are evaluated on the same 142 held-out action windows and 466 held-out localization queries. The fixed final checkpoint must restore weights, AdamW, RNG and physical action before `7204283` dispatches 20 clean and 120 fixed exposed Plus cases directly. No new trained checkpoint or policy scores exist at this snapshot. [Slurm dependency chain](scheduler_submission.json)

## Actual admission and reproducibility

The independent six-task gradient audit passed. The capacity scan for `7204282` admitted training at **399,711,037,568 B** including existing commitments and the new reservation. H100 `7204406` is running, with endpoint controller `7204283` active. A separate CPU readback using original clean proprioception reproduced all 466 historical held-out geometry coordinates, maximum normalized error 8.88e-16. That check fitted nothing on validation. No new control score is available. [H100 receipt](production/submission.json) · [Capacity](production/capacity_at_admission.json) · [Geometry readback](geometry_readback.json)

The live H100 completed matched-native testing on 142 action windows and 466 localization queries and restored the 5k starting optimizer. It has retained real training updates. The first auxiliary update at cumulative step 5004 has nonzero video LoRA gradient and zero direct auxiliary gradient outside the current wrist slot. This is a training observation only. [Actual updates](production/GPU_7204406/updates.jsonl)
# 腕部位置持出验证的中途回读

233 个完全相同的独立窗中，候选 7.5k 与原生 10k 的 466 个检索位置有 **464** 个格一致，一格内命中 **286/466 对 288/466**。平均像素误差的分示范差为候选高 0.086，动作 MAE 0.0119612 对 0.0120301。两端步数不同，离线变化小，尚无新的闭环分数。[独立配对](production/GPU_7204406/midpoint_independent_readback.json)

`7204406` 正常结束。新增 5,000 次 clean 更新覆盖 308 条原始训练示范。10k checkpoint、更新日志、比较记录及持出文件均已重新校验哈希，全量恢复凭证通过。原生与对齐 10k 的同窗动作 MAE 为 0.0120301、0.0120196，一格内定位 288/466、287/466。首片 `7206687` 已提交，原节点 CPU 槽满，将同一待运行作业移到刚验收同协议的备用 H100 节点。固定评测代码和病例保持一致。[完成回执](production/GPU_7204406/completed.json) · [持出比较](production/GPU_7204406/comparison_clean.json) · [同一作业更新](development/node_update_7206687.json)

H100 `7206687` 正常结束。所有 20 案与原生 10k 的真实起点和随机数规则匹配，双方 clean 均为 **20/20**。Plus 成绩以独立分片验收为准。[Clean 配对](development/verified_paired_10k_clean20_plus0.json)

