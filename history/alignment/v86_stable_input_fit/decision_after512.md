# 512步拟合后的执行决定

UTC 2026-11-18T22:06:20.845067+00:00。三GPU/独立CPU/报告CPU全部COMPLETED0:0；1536次真实更新，三个末端完整optimizer/RNG checkpoint均保留。原始曲线与测量点已检查。

| 条件 | 固定训练池FM512 | 独立验证FM512 | 验证256→512 |
|---|---:|---:|---:|
| joint_reference | 0.097229 | 0.255088 | 0.268568→0.255088 |
| fixed_nonhead_reference | 0.149887 | 0.251150 | 0.272636→0.251150 |
| fixed_nonhead_random | 0.246736 | 0.363137 | 0.531618→0.363137 |

预训练完整头的固定输入前期更快，但512时验证0.251150与联合0.255088接近；不能把早期16步的退化扩大成“联合训练持续失效”或“冻结必然更好”。联合训练池0.097229优于固定0.149887，验证却接近，提示数据量与泛化仍需检查，不证明唯一原因。

从头训练头也学到了目标：验证1.195354→0.363137，最后256→512仍下降，不能称收敛或所有新头训练失败。该组预算/架构/LR匹配但预训练先验不同；本轮仅20训练episodes，不能说覆盖全部308。各组512样本曝光，多次噪声不是独立新示范。

这些是FM目标学习与独立窗口进展，不是控制成功。旧v6全新多层头5000步曾验证FM0.134但clean0/4，说明仅靠loss决定扩步不可靠；旧v6使用不同precision/readout/训练配置，不与本轮作单因素因果比较，也不重跑其旧模型。

## 下一项实际执行

按查看新控制结果前锁定的规则，选本轮最后512 clean验证最小者fixed_nonhead_reference，模型SHA 21e691ffcbce6ebcac72afd16f436333ac004d39445cd13e100e68e0984fa6e5。最低分与联合差距小，不宣称其控制更优。新20条clean开发评测覆盖十任务、初始化7/8各一，无成功筛选；复用原v80案例、canonical状态/RGB/proprio/instruction、8动作重规划、每trial counter/cache/RNG重置、video7+i/action8+i。H100与canonical platinum8462y+ CPU固定。

GPU7162520/7162521正在运行，各10例；CPU7162522 afterok等待。模型恢复后先检loss-only头移除动作不变、真实32-token读取、IPC一致与reset，然后guard通过才执行案例。真实520-step失败不重跑，基础设施问题不当作策略失败。0新增OOD，0新训练更新；不能把排队/运行算完成。

后续是否扩大训练覆盖、如何保留/更换接口，要结合真实控制结果，不能仅据本次loss下降或多加步数作决定。原native7500 clean20/20与OOD三组历史结果不改；C0见过libero_all。所有新训练仅clean LIBERO10，本轮没有Plus训练图像、环境增强或动作创新量加权。

成本2770GPU秒=0.76944小时，含加载/验证/保存/锁等待，不是纯训练；CPU独立核验1秒、报告107秒。Shared实测394,353,428,992 bytes，低于400GB；checkpoint增长与旧文件均保留。

[真实曲线](/path/to/shared/assets/cosmos_visual_alignment/v86_stable_input_fit/review/20261118T214419Z/learning_curves.png) · [原始测量CSV](/path/to/shared/assets/cosmos_visual_alignment/v86_stable_input_fit/review/20261118T214419Z/offline_points.csv) · [详细报告](/path/to/shared/assets/cosmos_visual_alignment/v86_stable_input_fit/review/20261118T214419Z/findings.md) · [当前clean评测](../v87_clean_control/README.md)。OOD接近clean仍未达成。
