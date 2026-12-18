# 实际1651步前缀的梯度尖峰检查

The largest observed weighted-model preclip gradient also appears at the identical sample/augmentation in both controls; global clip1 already applies. No evidence here of a new-method-specific instability. Descriptive logs, not an isolated causal timing benchmark or control result.

最大新方法尖峰：step1093，episode365:frame150。

| Setting | Preclip gradient norm | Action FM | Video FM |
|---|---:|---:|---:|
| background_aug | 29.703602 | 3.879174 | 0.17855168879032135 |
| uniform_memory | 27.286503 | 3.291088 | 0.17914435267448425 |
| weighted_memory | 27.469954 | 3.296921 | 0.1787879317998886 |

所有1651步的样本顺序、增强元数据和video-loss可用位置均与两个旧对照一致。全10个尖峰的所有三模型原始行均保留。
原global clip=1已存在；没有为当前图新增裁剪、改权重或重启。不能把单个梯度尖峰当作训练发散，也不能把有裁剪当作已证明收敛。

{
  "background_aug": {
    "updates": 1651,
    "unique_episodes": 308,
    "unique_windows": 1644,
    "maximum_preclip_gradient_norm": 29.703601837158203,
    "updates_clipped": 289,
    "median_update_seconds": 1.4285713069839403,
    "mean_update_seconds": 1.4544474674651917
  },
  "uniform_memory": {
    "updates": 1651,
    "unique_episodes": 308,
    "unique_windows": 1644,
    "maximum_preclip_gradient_norm": 27.286502838134766,
    "updates_clipped": 300,
    "median_update_seconds": 1.4304675940657035,
    "mean_update_seconds": 1.4541397752200955
  },
  "weighted_memory": {
    "updates": 1651,
    "unique_episodes": 308,
    "unique_windows": 1644,
    "maximum_preclip_gradient_norm": 27.469953536987305,
    "updates_clipped": 302,
    "median_update_seconds": 1.4479767810553312,
    "mean_update_seconds": 1.4796730219969652
  }
}
