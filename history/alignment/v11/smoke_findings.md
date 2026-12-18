# v11 actual smoke and admission

Smoke6867859 completed on one H100:699 allocated GPU-seconds, Slurm COMPLETED/0:0. Both augmentation_only and teacher_anchored completed16 updates, original C0 parity, native four-step inference/routing, parameter restore max difference0 and all-loss/augmentation restore.

The original v8 augmentation-only16-update prefix matches exactly, including sample/task/episode, action/clean/augmented/video/unused memory-MSE losses, weight and gradient norm. This is an implementation replay, not a new2000-step control or independent success-rate replicate.

For the teacher arm, frozen original-clean Theia targets remain detached and loss-only. Actual teacher-only gradients reach video Q/V LoRA in blocks0–17 and H17 used by the augmented action pass; no direct gradient to the action expert from the teacher loss. Same future-initial-noise tensor across clean/augmented branches verified. First-window action gradient norm at H17=.00056100334 and weighted teacher gradient=.00000126648365; these are one-window probes, not evidence of global dominance or control gain.

Actual teacher median update1.460284s (full exact value in pilot_admission.json); p90 and startup/component overhead imply5025.92s estimated full2000 training with safety margin. Evaluation estimate2842.5s uses actual previous same-online-model40-trial1695s with1.5x+300s. Full cap7200s/eval cap3600s, priorv10actual4885+smoke699+both caps=16384GPU-seconds, below18000. It is a worst-case admission, not completed usage or whole-project billing.

Independent C0 full2000 job6868084 submitted and verified RUNNING, ece/coe-gpu/coe-ice, one H100 node compute-node,8CPU96GB,2h limit. It inherits no smoke or v10 trained parameters. Sources101 remain frozen. CPU pipeline6868148 audits the completed old80 controls,40 paired starts and actual loss plotting before new evaluation admission. New rollout success remains unavailable.

The primary controls are completed v8 augmentation_only and memory_consistency2000 using identical augmentation/action-video training objectives and original data split, not v7 clean-only controls. Full/eval CPU gates verify actual terminal completion, finite retained checkpoint, exact data coverage/source/restore and fixed40-case contract before any new rollout. No reserved or formal cases are used.
