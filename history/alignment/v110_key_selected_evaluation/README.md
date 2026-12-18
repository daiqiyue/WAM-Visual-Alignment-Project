# Evaluation of the completed native action-key cohort

This is the next evaluation of actual v107 completed models, not a rerun of v3final, not reuse of v100 scores, and not failed32 continuation. Execution planSHA b9795d527bf5fb5198705eca16094478e6af57cd12a05d44786f2fe05acab7ef is frozen. The historical v3/v4 and all old model files are preserved.

CPU7177834 completed7contracts. Tests covered the actual canonical140case identities and current-only input archive, inherited reset behavior, atomic leases, rejection of old-policy artifacts, selection constraints and missing-timing handling. This is CPU evidence, not deployment, renderer, IPC or control qualification of the new models.

| Stage | Handle | State at setup |
|---|---|---|
| Require three completed20000models and independentCPUproof | 7176964 | pending actual training |
| Fresh total/shared capacity and selected-model admission | 7178047 | pending after7176964 and7177834 |
| New60clean trials, three arms, max2active | 7178048 | pending admission |
| Strict60case CPUsummary | 7178049 | pending clean completion |
| Review complete clean outcomes and deployment contracts | AIreview | not run |
| Fixed360OOD trials and strict420summary | no jobs submitted | not run |

Selection is independently minimum full142clean validation actionFM among5000/10000/15000/20000milestones, ties earlier. Resource-resume checkpoints and partial/qualification models are forbidden. Clean rollout/OOD outcomes cannot select weights.

Inference uses v104Runtime, retains784memory, original actionDiT/QVLoRA/videoLoRA/8residual readers,4sampling steps and8executed actions per replan. Actual selected step is checked on strictFP32load and physical-action roundtrip; deployment must verify8readers×4steps, querypositions0..7, reset/caches/RNG and teacher absence. Raw input contains only currentRGB/proprio; future-noise latent positions remain present. No future frames/states/actions enter the policy.

The same20clean+120OOD case identities perarm are inherited before seeing any new outcome. OOD comprises lighting/background/image-noise on the previously exposedLIBERO10/Long visual development subset. Not fullPlus or unseenfinal. Match starting states and RNG rules; never claim diverged trajectories stay in identical states. Valid step-limit failures are not rerun. Infrastructure failures retain logs and claims until authoritative recovery.

All new videos/model assets go toShared v110_action_key_selected; small code/status stays personal. Start withmax2active under1.75GBasset cap and1.8GBtotal eval/log reservation; fresh400GBglobal admission required. Capacity rejection is a pause/audit condition, never a reason to prune unfavorable outcomes. Existing results are not deleted.

Source[execution_plan.json](execution_plan.json), cases[evaluation_protocol.json](evaluation_protocol.json), actual submissions[jobs.json](jobs.json). OOD requires a new complete clean summary and explicit recordedAIreview(never fabricated human review), plus unchanged selected models and fresh capacity. New completed models and new results are currently unavailable.

2026-11-20 update. All three arms completed 20,000 updates. Independent training verifier 7176964 and execution verifier 7178819 completed. The locked full-142-window clean validation rule selects step 20,000 for none (action FM 0.004293432), step 5,000 for current (0.004314053), and step 5,000 for future (0.004306945). The 20k current and future validation losses are higher than their own 5k values. Clean evaluation capacity verification has started. The 60 new clean rollouts and new OOD outcomes are still pending. [Training proof](../v107_action_key_main/completed.json) · [Fixed validation measurements](../v107_action_key_main/training_review/validation_full142_latest.csv)

The assigned GPU jobs and independent CPU 7178049 verified all 60 new clean rollouts. Successes were 20/20 without alignment and 19/20 each for current and future. Both aligned checkpoints failed the same case, `clean_t02_i08`, at the step limit. OOD review CPU 7187890 and dispatch CPU 7187891 were submitted. The dispatcher will preserve all 360 locked OOD trials and occupy at most two GPU shard slots at a time under the existing limit. No new OOD result is available yet. [Clean summary](clean_results/summary.json) · [Plus job receipt](ood_jobs.json)
## 首个 Plus 分片与渲染恢复

无对齐 20k 的首片 7188098_0 正常完成，20 个有效案例中成功 16 个。同一 20 个起点上原生无对齐 5k 成功 18 个，差异是两个背景纹理案例，其结果均保留。该片按任务顺序排列，仅覆盖整体 Plus 开发清单的一部分。 [逐案例核验](observed_partial_ood.json)

当前对齐首片 7188099_6 在任何策略动作前被相机 RGB 逐字节预检拒绝。物理初始状态、关节观测和指令相符。控制作业 7187891 正常记录失败后停止，没有把它记为策略失败。新作业 7188543 已确认保留有效的无对齐分片和失败记录，继续原清单。重试仅在确认零动作和零计分后转到另一已验证节点，仍启用原严格预检。 [故障状态](infrastructure_attempts/renderer_GPU_7188099/status.json) · [当前调度](ood_recovery_progress.json)

