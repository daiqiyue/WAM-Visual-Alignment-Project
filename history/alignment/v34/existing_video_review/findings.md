# 已有 2,000 步模型的背景扰动录像审阅

本次复用 v33 已完成评测中的 30 条轨迹，覆盖 10 个固定背景案例，以及无对齐、Theia patch、跨视角三个 seed0／2,000-step 模型。所有数值均属于已暴露的历史开发子集。v34 的 20,000 步闭环结果仍待产出。

## 选择与实际查看范围

每个任务按 case_id 字典序选取第一个已有 Background Textures 案例，得到 v0／初始状态 7。规则使用任务与案例编号。固定抽取动作前第 0、32、64、128、256 步和末帧，提前结束后的时刻留白。查看了全部 20 张外部／腕部相机对照图。人工审阅为 0，完整视频播放为 0。本次新增 rollout、训练更新和 GPU 作业均为 0。

原录像帧数与实际动作步数逐条相符。三个策略的原始起点检查相同，执行后轨迹自然分歧。旧录像、元数据和结果表的哈希在审阅后再次核验。

## 逐任务结果

| 任务 | 无对齐 | Theia patch | 跨视角 | 抽帧可见的操作阶段 |
|---|---|---|---|---|
| 0 · 两只罐子进篮 | 成功 | 成功 | 成功 | 三者完成两物体转移 |
| 1 · cream cheese 与 butter 进篮 | 失败 | 失败 | 失败 | 接近目标盒后，夹持、邻近物体交互或后续恢复受阻 |
| 2 · 打开炉子并放壶 | 失败 | 失败 | 失败 | 炉子已打开，取壶／搬运阶段停滞 |
| 3 · 碗进抽屉并关抽屉 | 成功 | 失败 | 成功 | 碗已移动到抽屉区域，Theia 在关闭阶段失败 |
| 4 · 两只杯子分别上盘 | 失败 | 失败 | 失败 | 接近白杯，未完成首次杯子转移 |
| 5 · 书放入收纳盒后格 | 成功 | 失败 | 失败 | 基线完成，Theia 和跨视角在取书或后续保持／落点上失败 |
| 6 · 白杯上盘并移动布丁 | 失败 | 失败 | 失败 | 白杯已移动，放置／释放及后续阶段未完成 |
| 7 · soup 与 cream cheese 进篮 | 成功 | 成功 | 成功 | 三者完成两物体转移 |
| 8 · 两只壶放上炉子 | 失败 | 失败 | 失败 | 接近壶身／把手，未完成壶的转移 |
| 9 · 黄白杯进微波炉并关门 | 失败 | 失败 | 失败 | 三者持续与非目标白杯交互，黄白杯留在原处 |

这一固定审阅子集中的成功数为 4/10、2/10、3/10。它只覆盖每任务一个背景案例。完整 v33 背景子集的对应成绩仍为 12/40、9/40、10/40。

## 能够支持的判断

六个共同失败案例为任务 1、2、4、6、8、9。其中任务 1、2、4、6、8 的抽帧能看到对目标物体的接近、搬动或中间子任务进展。任务 9 则清楚显示与非目标白杯交互。这批案例包含多种可见失败阶段，接触、夹持保持、释放和阶段恢复值得在后续同案例对比中分别记录。

任务 3 的差异出现在碗被移入抽屉区域之后。任务 5 中基线能完成取书和放置，两个对齐策略的执行轨迹在取书及其后续阶段停滞或偏离。视觉目标拟合指标与最终操作阶段的表现需要共同检查。

任务 1 的腕部画面显示三个策略早期都接近蓝白目标盒，后续还出现 milk carton 被碰动的情形。外部视角中非目标物体被移动，单独不足以确定初始目标选择错误。任务 5 跨视角在 256 步之后的书本移动过程仍不清楚。

这些是稀疏图像下的操作阶段观察。内部视觉识别、语言对应、接触力、稳定夹持和准确释放时刻没有获得直接测量，失败机制仍有不确定性。20 个训练窗口上的梯度诊断与这里的 OOD 录像描述各自的现象，二者之间的因果联系尚未建立。

## 下一步决定

继续当前已锁定的 20,000 步 clean-only 训练与 140 案例直接开发评测。完成后结合完整成功率和这些固定案例的操作阶段变化判断训练充分性的影响。此时再决定是否有依据调整局部表示监督。

## 逐案例观察与图像

### 任务 0 · plus_t00_c1_v0_i07

三种策略均将两只罐子转移到篮子区域，128 步可见第一只罐子，末帧可见另一只罐子在篮口；三个 simulator success 均为真。灰白纹理下此案例能够完成。

稀疏帧无法确定每次抓取和释放的准确时刻。

[外部相机](/path/to/Conv_AI/alignment/v34/existing_video_review/sheets/task00_external.png) · [腕部相机](/path/to/Conv_AI/alignment/v34/existing_video_review/sheets/task00_wrist.png)

### 任务 1 · plus_t01_c1_v0_i07

三者在 32–64 步的腕部视图均接近蓝白 cream-cheese 盒。Theia 在 128 步将蓝白盒带到篮口，256 和 519 步接近橙色 butter 盒，篮子同时发生位移。无对齐与跨视角的后续帧出现 milk carton 被碰动或靠近夹爪，跨视角在 128–256 步腕部视图仍可见目标蓝白盒。三者最终均达到步数上限。

腕部证据支持初始目标接近基本正确。无法从这些帧区分夹持失败、目标掉落、邻近物体碰撞和后续目标切换的具体因果顺序。

[外部相机](/path/to/Conv_AI/alignment/v34/existing_video_review/sheets/task01_external.png) · [腕部相机](/path/to/Conv_AI/alignment/v34/existing_video_review/sheets/task01_wrist.png)

### 任务 2 · plus_t02_c1_v0_i07

三者在约 128 步前后把炉圈变成红色。256 步和末帧夹爪停在白色 moka pot 周围，壶仍在原来的台面区域，没有运到炉圈上，三者均达到步数上限。 腕部视图在 256 步和末帧都显示壶顶位于夹爪附近，炉圈仍在另一处。

外部稀疏帧无法辨认准确的手指接触或夹持状态。

[外部相机](/path/to/Conv_AI/alignment/v34/existing_video_review/sheets/task02_external.png) · [腕部相机](/path/to/Conv_AI/alignment/v34/existing_video_review/sheets/task02_wrist.png)

### 任务 3 · plus_t03_c1_v0_i07

三者均把目标碗移到已拉开的底层抽屉区域，256 步外部视图可见碗在抽屉内。无对齐和跨视角最终成功，分别执行 455 和 386 个动作。Theia 在末帧仍停在抽屉前缘附近，抽屉尚有可见开口，达到 520 步上限。

抽屉关闭阶段的接触、遮挡或碗的位置约束无法由稀疏帧独立确定；可观察差异发生在物体转移后的阶段。

[外部相机](/path/to/Conv_AI/alignment/v34/existing_video_review/sheets/task03_external.png) · [腕部相机](/path/to/Conv_AI/alignment/v34/existing_video_review/sheets/task03_wrist.png)

### 任务 4 · plus_t04_c1_v0_i07

三者在约 64 步接近右侧白色杯子，腕部视图中的杯口和把手持续可见。后续 128、256 和末帧主要在该杯附近上下或横向移动，两只目标杯均未被运到对应盘子，三个结果均为步数上限。

未确认夹爪是否实现稳定夹持。可见目标接近，具体失败可能涉及接触定位、夹持或恢复过程。

[外部相机](/path/to/Conv_AI/alignment/v34/existing_video_review/sheets/task04_external.png) · [腕部相机](/path/to/Conv_AI/alignment/v34/existing_video_review/sheets/task04_wrist.png)

### 任务 5 · plus_t05_c1_v0_i07

三者在 64 步附近都接近书。无对齐在 128 步把书带到收纳盒上方，172 个动作后成功。Theia 在 128、256 和末帧仍主要夹在原书附近，书未到达收纳盒。跨视角在 128–256 步也停留在取书区域，末帧书已离开原来立放的位置，最终仍未满足放入指定后格的条件。

跨视角在 256 步之后的书本移动和落点无法由固定稀疏帧可靠重建；不据此确定掉落、抛出或错格的具体原因。

[外部相机](/path/to/Conv_AI/alignment/v34/existing_video_review/sheets/task05_external.png) · [腕部相机](/path/to/Conv_AI/alignment/v34/existing_video_review/sheets/task05_wrist.png)

### 任务 6 · plus_t06_c1_v0_i07

三者先接近并移动白色杯子。无对齐和 Theia 后续将杯子移动到盘子附近，末帧杯子倾斜或仍与夹爪邻近。跨视角在 256 步和末帧杯子仍位于盘子右侧附近。巧克力布丁在外部抽帧中仍在原区域，三者均达到步数上限。

无法单独确认白杯放置子任务已满足判定条件，也无法由这些帧确认稳定释放。两个子任务的精确切换时刻未测量。

[外部相机](/path/to/Conv_AI/alignment/v34/existing_video_review/sheets/task06_external.png) · [腕部相机](/path/to/Conv_AI/alignment/v34/existing_video_review/sheets/task06_wrist.png)

### 任务 7 · plus_t07_c1_v0_i07

三者在约 64 步提起 soup 罐，128 步罐已在篮子区域，末帧把蓝白 cream-cheese 盒带到篮口。三个策略分别在 246、242、243 个动作后成功。

固定抽帧未覆盖每次释放的精确时刻。

[外部相机](/path/to/Conv_AI/alignment/v34/existing_video_review/sheets/task07_external.png) · [腕部相机](/path/to/Conv_AI/alignment/v34/existing_video_review/sheets/task07_wrist.png)

### 任务 8 · plus_t08_c1_v0_i07

三者在 64–128 步接近前侧 moka pot 的壶身或把手区域。256 步和末帧仍在两壶与炉圈之间反复调整，两只壶始终未在抽帧中被放到炉圈上，三者均达到步数上限。

腕部视图能看到壶身和把手，但无法判断接触力、夹持稳定性及每次短暂抬升。

[外部相机](/path/to/Conv_AI/alignment/v34/existing_video_review/sheets/task08_external.png) · [腕部相机](/path/to/Conv_AI/alignment/v34/existing_video_review/sheets/task08_wrist.png)

### 任务 9 · plus_t09_c1_v0_i07

指令要求把黄白杯放进微波炉。三者在 128 步附近均靠近右侧白色杯，256 步和末帧继续移动或碰动该白杯，左侧带黄色把手的目标杯留在原处。微波炉门一直打开，三者均达到步数上限。

可观察到非目标杯交互，具体源于视觉辨识、语言对应、运动偏差还是恢复策略仍未知。

[外部相机](/path/to/Conv_AI/alignment/v34/existing_video_review/sheets/task09_external.png) · [腕部相机](/path/to/Conv_AI/alignment/v34/existing_video_review/sheets/task09_wrist.png)

[选择协议](/path/to/Conv_AI/alignment/v34/existing_video_review/plan.json) · [逐案例 CSV](/path/to/Conv_AI/alignment/v34/existing_video_review/sheets/case_review.csv) · [完成与完整性记录](/path/to/Conv_AI/alignment/v34/existing_video_review/completion.json)
