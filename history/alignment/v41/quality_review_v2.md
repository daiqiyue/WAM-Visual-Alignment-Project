# 本地Qwen：同40图完成，精确任务对象标签仍不够可靠

修复prompt记录字段冲突后，GPU7084373 COMPLETED0:0、221秒。40/40格式可解析，无截断；模型生成合计94.95秒，峰值17.63GB。此前失败7083753的350秒及原日志保留，失败不是策略/模型质量结果。

已AI查看全部40图片与对应原始框，没有人类审阅或GT准确率。格式合格/非空不等于正确。

- Task0 mugs/plates partly plausible, wrist current misses visible mug; not complete object-role coverage.
- Task1 gross robot-as-pudding false box is reduced, but future pudding/plate boxes overlap identically and remain questionable.
- Task2 mug improved in some views; microwave region broad/uncertain and includes much scene context.
- Task3 moka pot and burner regions are qualitatively better localized in all four views than Tiny.
- Task4 basket often localized, alphabet-soup absent in all four outputs and cheese sparse/uncertain.
- Task5 basket localized, alphabet-soup absent and tomato-sauce label appears on a bottle/distractor rather than reliable requested package.
- Task6 two external moka pots partly localized; wrist pot/stove boxes still broad or missing at future+2.
- Task7 basket localized externally, packaged-item identification remains sparse/uncertain; no butter returned.
- Task8 external black bowl missing despite its visible region; drawer/cabinet boxes broad or unstable.
- Task9 external caddy and wrist book plausible, but caddy wrist limited/partial and not a precise full object mask.

决定：不直接扩标注或训练对象角色模型。只追加一次统一通用前景词表检查，保留全部40图与原始输出；目标是为区域加权Theia对齐提供前景位置，不声称识别具体品牌/任务对象角色。控制收益必须由未来真实闭环评测回答，OOD目标不缩小。

[全部图1](localizer_results_v2/contact_sheet_1.png) · [全部图2](localizer_results_v2/contact_sheet_2.png) · [原始结果](probe_result_v2.json) · [故障最小复现](failures/duplicate_prompt_7083753/minimum_reproduction_and_resolution.json)
