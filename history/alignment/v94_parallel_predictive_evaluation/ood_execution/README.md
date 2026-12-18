# 固定5000、已锁清单的单seed OOD开发评测

clean的60条已由CPU7166400完整核验：none19/20、current19/20、future20/20。future仅在clean_t02_i08相对两对照败转胜，0例胜转败；这不是普遍收益证明。原future4条结果经恢复保持动作/录像/contract SHA及真实结局不变，预算history恰60个不同trial，没有重复。

Codex在查看完整clean证据后记录AI审阅准入，不声称有人类审阅。所有checkpoint仍为训练前固定的5000，所有120个OOD案例/模型也在训练前已固定；不依据新OOD选参数或checkpoint，不增加训练。v3正式3278条结果不改、不补跑、不作为未见测试。

## 实际执行

CPU7166615 COMPLETED0:0/120秒：110个来源哈希、18个唯一分片、360个唯一模型/案例组合、各模型光照40/背景40/传感器40、canonical refs、旧60条无重复及最新容量均通过。

Shared实测397,169,612,800B，加整个本轮评测资产剩余额度与日志预留2,030,579,072B仍低于400,000,000,000B。原2.1GB评测资产上限、单trial224MB预约、最多四个并发写者保持；不删除旧checkpoint或结果。

GPU数组7166616_0–17已提交，最多四个同时运行。按分片交错安排none/current/future，避免先跑完一个模型再换另一个。当前首四项已RUNNING，尚未完成OOD rollout；排队项不能计成已完成。

使用H100/platinum8462y+、原8CPU/96GB/90分钟请求，不固定单节点，保留已不满足输入资格节点010-25的排除；每个实际分配都要通过原四次零动作reset及逐案例canonical输入检查。没有因节点不匹配而放宽guard。节点和数组索引记录在各attempt/status.json，最终时延/资源成本需披露实际分配，不把节点/IO差异当作方法因果效果。

## 唯一基础设施适配

读取原未修改evaluate.py和模型恢复/采样/renderer；只注入已经CPU复现验证的完整目录重扫函数，防止日志.partial原子替换导致计数失败。固定扫描上限和所有科学配置不变。这不是新的alignment贡献，也没有未来教师进入动作输入。

每分片20案例。基础设施错误独立记载，已写出的有效结果须核验后复用；真实520步失败不重跑，不因失败缩小分母。未完成的分片不得假装完成或公布完整成绩。

这是**一个训练seed、已暴露LIBERO10/Long视觉开发子集**，不是完整LIBERO-Plus，也不是未见final。尚无OOD成绩，更没有已达成接近clean的证据。C0发布前见过libero_all，后训练仅308个clean LIBERO10训练episodes，71个验证episodes独立；没有Plus环境/图像或定向扰动增强进入训练。

[固定矩阵与来源](plan.json) · [CPU真实准入](CPU_admitted.json) · [真实提交回执](jobs.json) · [训练前140案例协议](../../v93_parallel_predictive_main/evaluation_protocol.json) · [clean原始结果](../clean_results/findings.md)。
