# v10 final mechanism and outcome

Mechanism fidelity tests completed: actual H17 teacher gradient reaches0–17 video blocks and action reads that representation; native init/prefix/exact restore passed. Forty first-chunk command sets differ from both references, yet all30 OOD success labels equalH8. Lower teacher loss is not an OOD control gain. Current/future source-layer change does not prove future-supervision causality; this is a Cosmos/Theia adaptation, not full original AGRA reproduction. See completed_findings.md.

Earlier mapping and snapshots:

# v10 mechanism mapping

|Component|Treatment|Actual state|
|---|---|---|
|Video/action initialization|Independent released C0; priorlibero_all|Actual smoke C0 parity passed; independent full2000 now running|
|Teacher|Same frozen Theia as v7|Actual GPU frozen teacher loaded; targets/loss/gradient checked|
|Auxiliary source|H8→H17 only, via auxiliary-local dictionary|Implemented|
|Actual action memory|Original H17 plus eight depth-reader residuals|Original feature dictionary unchanged by design; CPU actual loss/bridge check passed|
|Teacher projection/loss|Same LayerNorm2048/Linear768 and cosine loss|Inherited without rewriting|
|Time/view targets|Same RGB offsets0,2, two cameras,784 tokens, original valid-future mask|Inherited; CPU mask check passed|
|Training data/objectives|Original unaugmented v7 full-LIBERO-10 split/sampler, LR1e-5, coefficient.1|Planned unchanged|
|Matching controls|Saved v7 no-alignment and Theia-H8, both2000|Completed historical references; prefix replay required|
|Inference|Same native expert/reader,4 Euler steps,horizon8; teacher not forwarded|Actual fixed-window native GPU parity and exact inference passed|
|Interpretation|Layer choice reaches a different video-gradient depth|Hypothesis; no control benefit measured|

Do not claim H8 was unused: its residual path already reaches the action module.
CPU synthetic tensors do not establish pretrained-teacher or native-policy
fidelity. The next GPU stage must verify those before any pilot admission.

GPU入口复用v6更新/验证/恢复、v7优化器和原生动作一致性检查。
只适配冻结参数诊断和实际选中层的梯度位置，去除诊断后的AST完全一致；
数学路径未添加新动作目标或增强。H8前16次与旧v7完整训练前缀逐字段精确对照；
额外教师梯度/掩码/输入检查不进行优化器更新并恢复全部RNG与model模式。
真实H17梯度深度和性能仍待GPU证据，不把CPU独立张量梯度当成网络上游零梯度。

Actual smoke6866335 completed602GPU-seconds. Both16-update arms passed. Teacher-only initial nonzero video-LoRA gradients reach blocks0–8 forH8 and0–17 forH17. H8 original16-update prefix is exact; H17 changes supervision source, not action inputs or teacher. Full6866481 running; no new control score. See smoke_findings.md for scope and costs.

Measured1000: same20 validation sample keys verified across no-alignment/H8/H17; actual target/action means and episode-level differences in paired1000_findings.md. This is target-learning evidence, not closed-loop robustness. No policy, normalization, noise, teacher, loss weight or source layer changes were made after smoke; the full endpoint remains2000. CPU analysis code/pinned preflight evidence is separate from all85 frozen training sources.

Full2000 completion verified: all2000 sample/episode orders equal both old controls;1940 valid video objectives. End action validation does not retain1000 improvement. All-parameter/all-loss restore and sampler tests passed; CPU finite/source/initialization gate passed. Evaluation93-source contract is frozen while6867130 runs. Only Markdown/status/new outside orchestration helpers may change; do not modify any93 frozen sources. See training2000_findings.md.
