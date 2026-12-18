# 固定40张clean训练图：物体定位质量未通过

官方GroundingDINO Tiny固定版本已成功加载/运行，GPU7083011 COMPLETED0:0、233分配GPU秒；模型前向合计22.68秒、峰值分配1.63GB。8个公开文件690,308,043 bytes内容哈希已核对，CPU下载121秒。0策略更新、0rollout、0 Plus图片。

我实际查看两张完整contact sheet覆盖全部40图片，并读取40份labels/scores。只有AI视觉审阅，没有人类审阅或人工GT框；不能给检测准确率。40/40非空只说明检测器返回了东西。

| 数据任务指令 | 实际观察 |
|---|---|
| put the white mug on the left plate and put the yellow and white mug on the right plate | External mugs/plates partly localized, wrist mixed labels white mug yellow mug and duplicate overlapping boxes; no reliable role identity. |
| put the white mug on the plate and put the chocolate pudding to the right of the plate | External chocolate-pudding box encloses robot arm; wrist pudding labels overlap mug/plate regions. |
| put the yellow and white mug in the microwave and close it | All four images have no microwave label; mug-color assignments include distractors. Visibility of microwave is not ground-truth annotated. |
| turn on the stove and put the moka pot on it | Some real pot localization, but frying pan and wrist stove disk also called moka pot; external stove rectangle includes robot/cabinet. |
| put both the alphabet soup and the cream cheese box in the basket | External basket looks localized, multiple packaging-class confusions and robot/gripper regions called cheese box; wrist target basket missing as such. |
| put both the alphabet soup and the tomato sauce in the basket | External basket located, many duplicate/uncertain soup-can assignments; large wrist basket region labeled tomato sauce. |
| put both moka pots on the stove | Real pots partly located, additional robot/stove regions called moka pot; instance roles are ambiguous. |
| put both the cream cheese box and the butter in the basket | Some external basket/packaging localizations plausible, class/instance overlap and missing wrist basket label remain. |
| put the black bowl in the bottom drawer of the cabinet and close it | External black bowl localized; cabinet/drawer boxes broad and overlap robot; wrist labels contain broad ambiguous black regions. |
| pick up the book and place it in the back compartment of the caddy | External caddy partly localized, a yellow cup also called caddy; no unambiguous isolated book label, wrist mixed book caddy spans. |

决定：当前区域教师不够可靠，拒绝直接扩展标签或开展对象对齐训练。尚不能把“按物体对齐”的策略本身判为无效，因为它还没有训练；问题发生在标签选择器。下一项若推进，只替换离线定位器，在完全相同40图上比较并保留所有输出；不同时改Theia教师、层、head、学习率或loss。现有v37/v38/v39训练照常。

dataset task_index来自clean split，不与Plus案例编号直接互换；用原始指令辨认任务。

[全部40图之一](grounding_results/contact_sheet_1.png) · [全部40图之二](grounding_results/contact_sheet_2.png) · [所有原始框](grounding_results/all_detections.json) · [审阅记录](teacher_quality_review.json)
