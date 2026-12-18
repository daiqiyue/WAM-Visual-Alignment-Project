# 已有clean/OOD起点向量核对

对全部30个固定OOD案例，与同task的clean参考比较；没有读取成功率用于筛选。

| Item | Exact matches |
|---|---:|
| initial_state_vector_exact | 30/30 |
| proprio_sha_equal | 30/30 |
| instruction_exact | 30/30 |
| external_RGB_sha_equal | 0/30 |
| wrist_RGB_sha_equal | 6/30 |

Equality of saved MuJoCo state vectors/proprio does not prove equality of complete mjModel/dynamics parameters, wrappers or renderer. Clean/OOD benchmark score gap is not by itself an isolated causal visual-intervention effect. No new result, teacher, rollout or training.

逐案例的状态文件路径、哈希和最大绝对差保存在by_case.csv；不改变固定协议或旧结果。
