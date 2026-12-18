# v16：固定clean10的实际结果（OOD尚在运行）

All10 fixed old clean development cases, seed0/fixed5000; OOD still running; no checkpoint selection or universal robustness claim

| 模型 | 成功/案例 | 成功率 |
|---|---:|---:|
| native_official_aug | 10/10 | 100.0% |
| native_official_memory | 9/10 | 90.0% |

全部20条metadata、checkpoint绑定、reset/counter/cache/RNG及真实动作trace审核通过；两模型10个起点/首观察逐case精确配对。

对照失败→方法成功：[]；对照成功→方法失败：['clean_case009']。

真实520步失败原样保留，不为改善成绩重跑；基础设施错误不得充当策略失败。全部10clean均使用，不按成败挑案例；不是v3 final补跑。

这只是单seed的固定clean开发子集；完整OOD成功率尚不可用。固定5000权重不因本部分结果更换，继续完成既定80条。没有新GPU或rollout。
