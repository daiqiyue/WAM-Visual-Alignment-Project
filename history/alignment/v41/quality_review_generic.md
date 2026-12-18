# 更强本地定位器：统一通用类别检查完成，本轮不扩标签

GPU7084607 COMPLETED0:0、305秒；同40张clean RGB，与具体名称请求一一配对。40条JSON均可解析，无截断；模型生成120.55秒。已AI查看两张完整联系图和全部原始坐标，没有人类审阅/GT准确率。

通用词表有局部改善，但不能把非空框或JSON合格率称为正确率：

- Generic mug requests recover additional mugs in task0/2, but do not identify which mug is task-relevant.
- Task1 small plastic cup duplicates mug/plate locations; semantic ambiguities remain.
- Task3 external pot and burner plausible, but wrist moka pot is omitted in both offsets.
- Generic cans/boxes improve some task4 packaging coverage; many other visible packages remain unlocalized.
- Task5 returns one external can/basket, wrist mask coverage changes between can-only and basket-only across+2.
- Task6 external pot/burner reasonable, wrist pot box remains broad and includes burner/context.
- Task7 some generic boxes/basket located, but wrist cardboard-box label can cover most basket/context.
- Task8 external+2 returns five equally sized boxes at regular x intervals, inconsistent with visible drawer boundaries; no reliable fine ROI target.
- Task9 book/organizer plausible in several views, but some organizer boxes span partial background or are very narrow.

决定：不再进行本轮定位提示词扫描，不扩大这批伪标签，也不拿它们训练对象策略。保留具体名称和通用名称的所有40+40输出；它们是同40图片的两个预测版本，不是80个独立示范。对象区域对齐本身仍未训练，不能据此宣称该策略方法无效。

接下来优先完成四个正在运行的策略训练、已有独立核验和固定配对闭环，以真实控制结果决定后续；目标仍是可信的OOD提升，没有以定位检查替代。

本地Qwen资格总计876分配GPU秒（0.243 GPU小时），包括原序列化失败350秒、修复后221秒和通用变体305秒；CPU下载1496秒单列，旧Tiny探针233 GPU秒不混入该项。新策略更新/rollout均0。

[全部通用图1](localizer_results_generic/contact_sheet_1.png) · [全部通用图2](localizer_results_generic/contact_sheet_2.png) · [具体名称审阅](quality_review_v2.md) · [全部成本/限制](quality_review_generic.json)
