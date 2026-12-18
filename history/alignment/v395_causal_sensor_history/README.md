# Sensor recovery from causal frame history

The fixed v184 policy already scores 23/40 on the exposed sensor cases. A prior single-frame filter ended at the same 23/40, with one success gained and one lost. Earlier identical-wrist probes showed that changes in the external image alter representations on both views. The new diagnostic asks whether the external stream has useful independent variation over time or mostly persistent corruption. [Single-frame result](../v386_clean_sensor_calibration/README.md) · [Cross-camera observations](../v364_sensor_cross_view/README.md)

Replay the first 32 saved v184 commands for each of the fixed 40 sensor cases on the official local LIBERO-Plus wrapper. Verify the original first RGB in both views, instruction, proprioception, and complete physical-state hash. Capture the raw RGB inside the very same simulation step, immediately before the wrapper applies its perturbation. This raw image is only a measurement reference. Use the last two observed corrupted frames and current observed corrupted frame at steps 8, 16, 24 and 32. Compare the current input, ungated three-frame median and a half-blend of that median in patches whose low-pass intensity stayed stable. The latter never accepts task state, perturbation ID, raw RGB, future frames or success as an input. All filter parameters are fixed and unfitted. Replay also measures how much the same filter would alter an uncorrupted observation on the same trajectory.

The initial study is a paired image diagnostic with preserved witness arrays for later frozen-action checks. It reuses recorded commands and produces zero new policy rollout scores or optimizer updates. Cases cover all ten tasks, two sensor variants and two initializations per task, with Gaussian, zoom, motion blur, fog and glass blur reported separately. Preserved images stay only in personal scratch. The formal held-out cases stay sealed.

The CPU fixture passed. Lock `7242142` and first replay `7242143` completed successfully, with 10 exact starts and 40 causal frame comparisons. The remaining three replay shards `7242144`, `7242145`, `7242147` and the independent audit `7242148` were submitted. [Submission](submission.tsv) · [First exact replay](GPU_7242143_0/completed.json) · [Implementation](probe.py)

The matched frozen action diagnostic `7242169` waits for the independently verified replays. At every planned step it must reproduce the previously executed eight noisy-image commands exactly before comparing the proposed intervention. It gives the same v184 model the pre-perturbation image for a paired reference and the causally filtered image for the candidate. Both use the identical wrist observation, proprioception, instruction, and actual replan seed. The raw reference is never available to the candidate. The diagnostic compares first-four-step translation, rotation, and gripper disagreement across all 40 cases and makes no changes to the deployed policy. [Follow-up H100](action_submission.tsv)

## Exact paired image diagnostic

All four replay shards and CPU audit `7242148` completed. The 40 exact starts and 160 frozen time points covered all five sensor families. Median RGB RMSE against the raw render from the same simulation step is given on the 0–255 scale.

| Perturbation | Cases | Current | Three-frame median | Motion-gated half-blend |
| --- | ---: | ---: | ---: | ---: |
| Motion blur | 6 | 23.75 | 20.70 | 23.75 |
| Gaussian blur | 14 | 18.34 | 18.35 | 18.33 |
| Zoom blur | 2 | 19.67 | 20.55 | 19.68 |
| Fog | 14 | 63.12 | 57.94 | 63.12 |
| Glass blur | 4 | 18.16 | 19.37 | 18.15 |

Past frames measurably helped some perturbation families under a simple median, while the fixed motion gate removed most of that change. The paired image evidence by itself does not establish control improvement. The follow-up H100 `7242169` has started on the preserved frames. The candidate and parameters are unchanged. [All 160 paired measurements](verified.json)

## Frozen matched actions

H100 `7242169` completed in 331 allocated seconds with an unchanged policy fingerprint. All 160 blocks of commands from the actual perturbed images matched the original planned commands exactly, using the original seed at each recorded time point. The gated filter changed 145 images and 143 planned blocks. Relative to the action from the uncorrupted image at the same physical state, the case-equal first-four-step translation error changed from 0.075789 to 0.076001 and rotation from 0.016547 to 0.016580. The changes were +0.28% and +0.20%, with task-resampled intervals [−0.19%, +0.82%] and [−0.35%, +0.96%]. There were zero gripper disagreements in either condition. This fixed motion-gated median did not support a meaningful reduction in action error. No closed-loop evaluation was started for this filter. The stronger visual changes of the ungated median were measured only at the image level. [Independent paired action summary](action_paired_verified_20261122.json) · [Original H100 observations](action_GPU_7242169/completed.json)
