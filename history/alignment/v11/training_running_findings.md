# v11 training in progress

Actual6868084 RUNNING on H100; 71/2000 contiguous committed optimizer updates at 2026-11-08T06:37:01.128384+00:00. This is not a completed model or evaluation result.

First16 updates exactly reproduce this method’s own independent smoke, all losses/gradients/augmentation metadata included. All available task/episode/window draws match the original v8 augmentation-only schedule. Initial20-window clean and augmented action losses match the old control exactly: 0.001894491294 and 0.077067438560. Initial augmented Theia1-cosine 0.993197879195; clean readout 0.993482941389. These zero-update points are initialization/fidelity evidence, not learned gains.

101 frozen policy/training sources unchanged. Old80 control trials,40 paired starts and actual plotting passed CPU6868148 in15s. All new pipeline sources13 frozen before new outcome evaluation. Initial plots were inspected by the assistant, not a human reviewer. New teacher branch rollout results remain unavailable.

CPU gate6868174 waits on the same training job. Only terminal COMPLETED/0:0, full2000/restore/sampling, actual sample-order/source/finite checkpoint checks and remaining cost admission can submit the one fixed40-case exposed-development evaluation and its CPU report. Real step-limit failures will not be rerun to improve scores. No reserved/formal cases run.

Same Theia teacher/H17/expert/reader/LoRA/LR/weight as the prior teacher recipe; exact existing v8 augmentation and half-clean/half-augmented action FM plus clean video FM. Original-clean real teacher patches remain loss-only, and the actual augmented action-reading H17 receives their gradient. Primary controls are the completed v8 matched augmentation arms. Different teacher/target space/projector/loss/cost from self-consistency must be disclosed, and improved loss will not substitute for control success.

Smoked actual699 plus priorv104885 plus remaining train7200/eval3600 maxima total16384GPU-seconds under18000. Completed whole-project costs are not represented by that cohort bound. Code/logs stay personal; checkpoint/assets stay team shared. No new success rate or goal-completion claim.
