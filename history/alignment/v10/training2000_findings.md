# H17：2000步训练已完成，固定40例评测正在运行

训练6866481 COMPLETED/0:0，实际2588 H100分配秒；独立C0开始，不继承smoke。2000次动作/教师优化器更新，1940次有效video FM反传，覆盖308 episodes、1987不同windows。与旧无对齐/H8两组的全部2000次episode/window顺序及video有效性逐项一致，不只是覆盖总数相同。

## 三个实际验证点

固定20窗口、10个posttraining episode-disjoint验证episodes；发布C0预训练已见libero_all。

|配置|动作FM 0→1000→2000|Theia对齐1-cos 0→1000→2000|
|---|---|---|
|无对齐|0.00189449→0.00190095→0.00193745|不适用|
|Theia-H8|0.00189449→0.00190199→0.00195108|0.993182→0.649084→0.544714|
|Theia-H17|0.00189449→0.00186357→0.00194460|0.993483→0.626078→0.523411|

H17中期动作loss改善没有保持到终点：1000→2000回升约4.35%。终点相对无对齐高0.37%，9/20窗口、5/10 episode均值改善；相对H8低0.33%，10/20窗口、5/10 episode均值改善。不能写成稳定动作验证收益。

同一Theia教师和损失定义下，H17终点对齐loss比H8低3.91%；1000→2000仍下降约16.4%，但只有三个测量点，不能宣布平台化。对齐主要拟合当前/首个代表未来RGB offset0/2的两视角patch；不是完整未来轨迹逐帧监督。Video验证loss没有记录，保持unavailable，不用训练曲线替代。

![Actual complete validation](evaluation/figures/validation_loss_completed2000.png)
![Raw complete training](evaluation/figures/training_loss_completed2000.png)

所有散点和原始CSV保留；线仅连接实际验证点或辅助100步训练均值。1k权重已保存，但保持预锁2k评测终点，不能事后改选1k来改善结果。

## 正确性和可恢复性

- H8前16步与旧H8完整训练前缀逐字段精确相同，H17全训练前16步与其独立smoke也精确一致；初始动作/bridge哈希与C0参考相同。
- 两组smoke的初始动作memory和原生4步采样动作一致；H17 teacher-only梯度实际到达video LoRA blocks0–17，旧H8为0–8，不是仅训练独立projector。
- 最终checkpoint的相同下一次更新，全部参数最大差异0，样本/action/auxiliary/video loss和梯度norm精确相同；额外检查更新随后回滚，不计入2000。
- 实际8×7动作、4步采样/32次深度路由、相同seed重复推理通过。没有改动作归一化、位置、时间精度、未来噪声槽和重规划。
- CPU gate6866515 COMPLETED/0:0，85 CPU秒，核对所有训练源快照、权重有限值、step2000和H17初始化；没有CUDA计算。

## 评测和当前边界

GPU开发评测6867130已核实RUNNING，最多3600分配秒；固定10 clean+30 Plus旧开发案例，全部从锁定2k checkpoint开始。两个匹配参考直接复用已完成v7：无对齐clean10/10、OOD15/30，H8 clean9/10、OOD16/30。评测93源文件锁定，plan身份0a34dbe8015e52787102af208afc523085e45016ea152e977b775ee934bed966。新模型SHA256：ab818463a92a7585f4726768990b87fba38f89cb7cd70fd88c00fd3a166bb980。

CPU最终汇总6867131排在评测终态后；成功率图6867159排在CPU汇总后，只有40条有效新结果及80对起点核验齐全才绘图。所有案例/收益/退化和实际视频都保留；真实520失败不重跑，缺失/基础设施错误不填0。

当前没有完整新成功率，不以目标loss下降声明鲁棒性。单seed、每任务每类一个已暴露案例，不是完整LIBERO-Plus或新正式测试；预留140例和v3 final未运行。v3/v4/v5/v7/v8/v9结果保持不变。全局目标尚未达到，先完成此固定对比再决定下一项。

## 资源和入口

已完成GPU成本：smoke602 + training2588 =3190秒；当前评测费用待终态，不把排队或上限当实际消耗。CPU门控85秒与绘图/分析另计，不当作GPU小时。新权重、动作样本和PNG/PDF在团队共享区，个人目录是原路径alias；代码、日志和Markdown在个人scratch。1k/2k锁定权重及所有旧阶段快照保留。

证据：evidence/training_completed_review.json、evaluation/learning_progress.md、evaluation/paired_validation2000.csv、evaluation/evidence/control2000_plan.json。逐案例/视频入口在评测后的evaluation/closedloop_report.md和control_gallery.html；尚未生成的完整结果不冒充完成。
