# v15 clean开发评测：10条全部完成

新模型9/10，匹配光度基线10/10。所有10个初始物理状态、相机/proprio/instruction输入与RNG/counter/cache/actions审核通过。

唯一差异是clean_case009（把黄白杯放进微波炉并关门）：基线成功，新模型真实520步失败。保留失败，不为改善分数重跑。单seed/10起点，不能据此宣布普遍退化或鲁棒性结论。

OOD30条仍在运行，本文件不填OOD成绩，不把未完成案例当失败；完整40及四组增损由既有CPU6890992统一审核。来源clean10_by_case.csv及evidence/clean10_completed_audit.json。
