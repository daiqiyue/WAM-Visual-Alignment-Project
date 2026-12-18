# 两条 clean 失败的补充画面检查

CPU7184283 已 COMPLETED0:0/21秒，读取现有录像和实际执行动作，未运行新策略或模拟器。AI实际查看了四张固定抽帧图，每段8帧；**不是完整逐帧录像审阅，没有人类审阅**。两条失败全部纳入，同任务 init7 成功案例作为参考。init7/init8 是不同起点，不能把它们称为同状态的配对干预。

| 案例 | 已记录结果 | AI从抽帧看到的现象 |
|---|---|---|
| clean_t08_i07 | 成功，404步 | 先搬一个壶到炉面，再操作第二个；最终记录为模拟器成功。 |
| clean_t08_i08 | 失败，520步 | 一个壶已在炉面上；后期第二个壶被操作并移向左侧，末帧没有显示它完成炉面放置。可描述为第二次搬运/放置未完成，不能断言具体是抓取、定位还是接触控制根因。 |
| clean_t09_i07 | 成功，248步 | 目标黄白杯被提起并搬向微波炉开口，后续画面显示操作门，记录为成功。 |
| clean_t09_i08 | 失败，520步 | 正确目标杯已被提起，随后在微波炉开口/门附近操作，后期多张画面姿态相近；最终「放入并关门」条件未达成。仅抽帧和遮挡不能可靠拆开杯子放置谓词与关门谓词各自的失败时刻。 |

这些画面说明两个案例有真实且部分正确的多阶段操作，不支持用它们证明全局动作路径没有执行或始终没有视觉目标。它们不能排除更细的实现问题，也不能确定是视觉表示、长时序阶段推进、动作头能力或接触误差造成失败。

四段原始执行动作均为有限7维值；夹爪命令均出现 -1/+1。失败两条最后50步的平均平移命令范数分别0.24298和0.61038，因此没有证据把失败称为「后期命令全零」。这些是命令量，不是实际位移；非零命令也不代表物体按预期运动。未按这两个数字比较控制质量。

本检查没有更改锁定final20k、clean18/20、两条520步失败或事先18/20 OOD门槛，不增加步数、不重跑失败。先完成已经提交的固定OOD，不能由这四段clean画面推断OOD收益。

原有 clean_review.json 中 visual_video_review=false 是准入当时的准确记录，保持不改；本补充AI抽帧检查的证据单独保存在 visual_review.json。完整机器记录见 completed.json，含输入录像、metadata、动作和图像的SHA256。新增2,564,096B在已准入的89,872,128B clean资产上限内，不动旧文件。

抽帧图与原视频：

- [摩卡壶 init7 成功抽帧](/path/to/shared/assets/cosmos_visual_alignment/v112_fresh_head_evaluation/clean_video_review/CPU_7184283/clean_t08_i07.png)
- [摩卡壶 init8 失败抽帧](/path/to/shared/assets/cosmos_visual_alignment/v112_fresh_head_evaluation/clean_video_review/CPU_7184283/clean_t08_i08.png)
- [微波炉 init7 成功抽帧](/path/to/shared/assets/cosmos_visual_alignment/v112_fresh_head_evaluation/clean_video_review/CPU_7184283/clean_t09_i07.png)
- [微波炉 init8 失败抽帧](/path/to/shared/assets/cosmos_visual_alignment/v112_fresh_head_evaluation/clean_video_review/CPU_7184283/clean_t09_i08.png)
- [两条失败及全部20案例原视频路径](../clean_results/rollouts.csv)
