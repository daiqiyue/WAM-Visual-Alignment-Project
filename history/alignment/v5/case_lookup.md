# Rollout case 编号查询

这是已有协议/录像元数据与所保存官方分类表的 CPU 对照，不运行评测，也不修改旧协议或结果。

## 编号规则

- v3 `plus/caseNNN` = `final_protocol_v3.json["plus"][NNN]`，从0开始；`clean/caseNNN` 使用独立的 clean 清单。必须同时看 suite，不能只看 caseNNN。
- case 序号不是 LIBERO-Plus 官方 ID；`id` 是所保存 libero_10 分类表的一基编号，`suite_index=id-1` 是对应 suite 列表零基索引。
- 同一正式 case 在各模型/seed 间对应相同任务和扰动配置。
- v5 `taskNN_plus` 的 NN 是下表基础任务序号，每任务只选1个旧开发 OOD 变体；不是 v3 caseNNN。`taskNN_clean` 是对应 clean init0。
- `difficulty_level` 是官方分类等级；`light_50` / `table_27` 等尾缀不是该等级。Sensor Noise 的 noise_code 另有算法与局部 severity 映射，不能与 difficulty 混用。

## v3 正式 Plus 编号范围

|task|基础任务（简写）|光照 case|背景纹理 case|传感器扰动 case|
|---:|---|---|---|---|
|00|字母汤罐、番茄酱放入篮子|000–002|003–005|006–008|
|01|奶油奶酪盒、黄油放入篮子|009–011|012–014|015–017|
|02|打开炉灶并放上摩卡壶|018–020|021–023|024–026|
|03|黑碗放入下层抽屉并关上|027–029|030–032|033–035|
|04|白杯放左盘、黄白杯放右盘|036–038|039–041|042–044|
|05|书放入收纳架后部|045–047|048–050|051–053|
|06|白杯放盘上、巧克力布丁放盘右侧|054–056|057–059|060–062|
|07|字母汤罐、奶油奶酪盒放入篮子|063–064|065–067|068–070|
|08|两只摩卡壶放上炉灶|071–073|074–076|077–079|
|09|黄白杯放入微波炉并关门|080–082|083–085|086–088|

task07 的光照只有2个正式变体，因此 case065 以后不能套用每任务固定9例的公式。完整149行（60 clean +89 Plus）见 [case_mapping_v3.csv](case_mapping_v3.csv)。

## v5 实际10个 OOD 变体

|case|任务|官方类别|Plus ID|尾缀|传感器具体操作 / 局部severity|官方difficulty|
|---|---|---|---:|---|---|---:|
|task00_plus|字母汤罐、番茄酱放入篮子|Light Conditions|2413|light_50|lighting_variant / 不适用|4|
|task01_plus|奶油奶酪盒、黄油放入篮子|Background Textures|183|tb_17|background_texture_variant / 不适用|1|
|task02_plus|打开炉灶并放上摩卡壶|Sensor Noise|1588|view_0_0_100_0_0_initstate_0_noise_25|zoom_blur / 5|4|
|task03_plus|黑碗放入下层抽屉并关上|Light Conditions|2330|light_49|lighting_variant / 不适用|4|
|task04_plus|白杯放左盘、黄白杯放右盘|Background Textures|210|table_27|background_texture_variant / 不适用|3|
|task05_plus|书放入收纳架后部|Sensor Noise|1730|view_0_0_100_0_0_initstate_0_noise_23|zoom_blur / 3|2|
|task06_plus|白杯放盘上、巧克力布丁放盘右侧|Light Conditions|2473|light_18|lighting_variant / 不适用|5|
|task07_plus|字母汤罐、奶油奶酪盒放入篮子|Background Textures|142|table_28|background_texture_variant / 不适用|3|
|task08_plus|两只摩卡壶放上炉灶|Sensor Noise|1869|view_0_0_100_0_0_initstate_0_noise_34|fog / 4|4|
|task09_plus|黄白杯放入微波炉并关门|Light Conditions|2338|light_10|lighting_variant / 不适用|5|

完整20行（10 clean +10 Plus）及元数据位置见 [case_mapping_v5.csv](case_mapping_v5.csv)。

## Sensor Noise 在当前官方 wrapper 中的实际映射

|noise_code|操作|函数内 severity|
|---|---|---|
|1–10|motion_blur 运动模糊|code|
|11–20|gaussian_blur 高斯模糊|code−10|
|21–30|zoom_blur 缩放模糊|code−20|
|31–40|fog 雾化|code−30|
|41–50|glass_blur 毛玻璃模糊|code−40|

这些不是统一的加性高斯噪声。当前 wrapper 对 agentview_image 应用该操作；腕部相机没有在这段代码中同样加扰动。noise 分支来自实际 env_wrapper.py 的 step/reset；编号后缀中的 view_0_0_100_0_0 为这里使用的基准视角参数，不应据此把这些例子另计成视角扰动。

## 证据

- final_protocol_v3.json；alignment/v3/formal_evaluate.py（enumerate 分配 case 序号）。
- alignment/v5/plan.json；两轮实际 svam_cosmos/seed0 的每例 metadata.json。
- alignment/vendor/LIBERO-plus/libero/libero/benchmark/task_classification.json 与 libero_suite_task_map.py。
- alignment/vendor/LIBERO-plus/libero/libero/envs/env_wrapper.py 的 noise 分支。
