# 剩余共同失败录像：CPU补充审阅

CPU作业6890626已完成28秒，只解码既有录像。按已固定规则补齐旧v14审阅清单之外的全部6个共同失败，配同任务clean录像，共12行录像来源（其中clean任务引用有重复），没有新增rollout。六组均为同一个v14光度基线策略。

| OOD案例 | 类别 | 与clean物理起点相同 | 与clean腕部原始输入哈希相同 | 抽帧 |
|---|---|---|---|---|
| plus_case014 | Sensor Noise | True | True | [PNG](/path/to/shared/assets/cosmos_visual_alignment/figures/v15_remaining_common_failure_videos/fixed_attempt0/plus_case014.png) |
| plus_case020 | Sensor Noise | True | True | [PNG](/path/to/shared/assets/cosmos_visual_alignment/figures/v15_remaining_common_failure_videos/fixed_attempt0/plus_case020.png) |
| plus_case022 | Background Textures | True | False | [PNG](/path/to/shared/assets/cosmos_visual_alignment/figures/v15_remaining_common_failure_videos/fixed_attempt0/plus_case022.png) |
| plus_case023 | Sensor Noise | True | True | [PNG](/path/to/shared/assets/cosmos_visual_alignment/figures/v15_remaining_common_failure_videos/fixed_attempt0/plus_case023.png) |
| plus_case028 | Background Textures | True | False | [PNG](/path/to/shared/assets/cosmos_visual_alignment/figures/v15_remaining_common_failure_videos/fixed_attempt0/plus_case028.png) |
| plus_case029 | Sensor Noise | True | False | [PNG](/path/to/shared/assets/cosmos_visual_alignment/figures/v15_remaining_common_failure_videos/fixed_attempt0/plus_case029.png) |

AI实际查看了全部6张抽帧图，新增人类审阅数为0。每行展示自身录像0%、50%、100%位置，后续图像不在相同时间或物理状态。

可直接支持的观察：014、020、023的外部相机可见浓雾覆盖，腕部视角仍清晰，且初始腕部原始输入哈希与clean相同；022和028的桌面纹理变化出现在两相机，物体仍可见；029的外部视角有明显模糊，腕部抽帧仍清晰。所有原始策略失败都保留为真实520步未完成，clean对照来自同一模型原有成功记录。

这些图像说明策略在仍有部分清晰视觉输入时会失败；不能据此判断没有读取腕部相机，不能将全部失败归于某个教师/未来分支，也不能从3个抽帧确定完整失败阶段。

## noise_50腕部哈希差异的排查

plus_case029与clean_case009的initial_sim_state、proprio及instruction一致，但首次原始wrist_image字节哈希不同。官方Plus env_wrapper.py的step/reset只向agentview_image写入噪声输出；glass_blur从传入的PIL外部图像构造新数组。该案例suffix被官方解析器剥离，实际读取的基础BDDL与clean BDDL文本相同。

目前没有保存首次原始相机像素，只有输入哈希和有损MP4。因而原始差异像素数、幅度以及具体渲染来源为unavailable，不能凭哈希不同说腕部也被glass_blur处理了。MP4右半幅像素差还受视频压缩影响，不用它冒充原始输入误差。暂未定位可复现的训练/推理代码错误。

12个旧模型在每个具体case内的首次输入哈希相同，v15将沿用原有相同case与渲染协议；这些跨clean/OOD比较的观察不改变原协议、不覆盖旧结果、不修改相机处理。v9的光学增强本来就只对外部相机施加，不能把这次现象解释成v9训练时同时污染两相机的错误。

下一步仍是完成固定v15训练和全部40条原定闭环，配对报告增损和历史共同失败子组，不新增相机消融或因这些图像挑选案例。
