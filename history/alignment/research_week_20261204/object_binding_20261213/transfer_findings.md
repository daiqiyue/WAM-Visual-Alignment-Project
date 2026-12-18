# Held-out-task object localization transfer

On eight leave-one-task-out fits, the current visual head and both coordinate controls were trained on only the other tasks' original training episodes. All transforms and input poses were independently checked. This reuses 790 registered original clean training frames and evaluates 165 frames from 46 held-out clean demonstrations. The held-out task's original training labels are excluded even from the fitted object-location prior. The feature extractor remains frozen and may have pretraining exposure beyond these recorded subsets.

| Lead before release | Source-only prior | Proprioceptive wrist-frame | Visual world-frame | Visual wrist-frame |
| --- | ---: | ---: | ---: | ---: |
| 16 commands, 45 episodes | 2.082 cm | 2.221 cm | 2.124 cm | 2.077 cm |
| 8 commands, 44 episodes | 2.066 cm | 2.170 cm | 1.954 cm | 1.956 cm |
| 0 commands, 43 episodes | 2.181 cm | 2.277 cm | 2.255 cm | 2.093 cm |

At the prespecified lead 8, visual wrist-frame supervision improves the proprioceptive comparator by 0.214 cm. It changes the matched visual world-frame result by only +0.002 cm error. The task-resampled interval on the gain versus the world frame is −0.357 to +0.420 cm. The earlier visual wrist-frame result at lead 0 is a secondary statistic. When the role is covered by source training, world and wrist means are 1.169 and 1.109 cm. With absent or unsupported source roles, the corresponding means are 2.456 and 2.549 cm. Some episodes contribute different roles across these strata. There is no evidence here that the wrist coordinate system by itself provides cross-task transfer. The primary gate did not pass.

Job 7732541 consumed six allocated CPU seconds and exited during summarization after the verifier incorrectly assumed one target observation per demonstration. Recovery 7732552 took three allocated CPU seconds, retaining the data, fitting objective and prior while averaging dependent target observations within episode in the task bootstrap. The original failure and source are retained. No official policy rollouts, OOD training or protected case reads occurred. [Protocol](transfer_protocol.md) · [Verified per-frame results](transfer_verified.json) · [Independent exclusion check](transfer_independent.json)
