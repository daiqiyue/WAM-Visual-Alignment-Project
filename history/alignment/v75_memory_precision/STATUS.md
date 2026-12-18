# 已完成只读精度与动作使用诊断

UTC 2026-11-18T12:13:36.936771+00:00

GPU7157446 COMPLETED0:0 /654秒；独立CPU7157681 COMPLETED0:0 /138秒。0训练更新、0新增计分rollout。结果见[findings.md](findings.md)和[CPU_verified.json](CPU_verified.json)。小残差部分被BF16加法舍入，仍有可表示变化和动作影响；不认定为根因，不修改gain/精度。
