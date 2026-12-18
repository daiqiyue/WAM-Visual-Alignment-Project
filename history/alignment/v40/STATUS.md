# v40：40图教师定位完成，质量门槛未通过

公开资产CPU7083010已COMPLETED0:0/121秒，GPU7083011已COMPLETED0:0/233秒。全部40图输出/联系表已实际AI查看，无人类审阅、无GT准确率。尽管40/40有框，多处类别和区域错误，不能直接用作训练标签。

策略训练not run，新增rollout0；不扩整库标签。下一项只比较更强离线定位器的同40图质量，原selector结果和资产保留；v37/v38/v39继续。[实际审阅与逐任务问题](teacher_quality_review.md)。

以下为此前阶段快照。

---

# v40实际状态

planned：公开模型选择性下载和40图clean定位检查。策略训练not run，新增闭环not run。当前没有定位质量或鲁棒性结果。

[冻结方案](grounding_probe_plan.json) · [资产合同](assets_plan.json)
