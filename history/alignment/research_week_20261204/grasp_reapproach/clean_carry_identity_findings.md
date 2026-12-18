# Held-object identity from original clean demonstrations

Slurm 7612314 completed. The fit used 2,800 held frames from 308 original demonstrations. Evaluation used 635 held frames from 70 disjoint clean demonstrations. The following numbers were checked against the stored probabilities and episode split.

| Readout | Correct identity | Mean identity accuracy across episodes | Correct among same-task identities | Real holds accepted | Other same-task identity rejected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Proprioception and history | 589/635 | 93.4% | 322/351 | 622/635 | 250/351 |
| Gripper-aligned DINOv2 and history | 632/635 | 99.5% | 348/351 | 615/635 | 351/351 |
| Mismatched training images | 340/635 | 56.1% | 75/351 | 630/635 | 33/351 |

Same-task ranking covers 351 frames whose task could involve two visually distinct labels. Each frame has one corresponding wrong-label query. Scores on all frames received equal weight in the registered gate. The episode-averaged column checks sensitivity to videos with more labeled frames. DINOv2 exceeds the stronger control by 6.8 percentage points on the registered identity metric and passes the clean transfer gate. It rejected at least one true held frame on 10 of 70 validation demonstrations, compared with seven for proprioception. Held-frame classification and empty-gripper detection are different tasks. The former uses clean frames with verified contact, and this test provides no policy success rates. [Fit and frozen probabilities](clean_carry_identity/verified.json) · [Slurm log](carry-identity-fit-7612314.log)

The course archive retained checksum-matched copies of the three heads and ten feature arrays. Measured shared usage was 399.380 GB, or 399.892 GB including the preexisting reserve. [Shared storage receipt](clean_carry_identity/shared_receipt.json)

## Transfer to the frozen development instants

All 59 locked instants passed renderer, executed-prefix, and contact checks. There were 16 truly empty and 43 genuinely held instances. The nine camera mismatches on the first rendering node received zero scores, and their unchanged cases passed on the recovery node. Thresholds were fixed on original clean training.

| Readout | Empty detections | False alarms on held objects | Detected empty alarms in earlier failures | Meets development readout gate |
| --- | ---: | ---: | ---: | --- |
| Proprioception and history | 8/16 | 2/43 | 5 | Yes |
| Gripper-aligned DINOv2 and history | 11/16 | 5/43 | 8 | No |
| Mismatched training images | 5/16 | 0/43 | 2 | No |

Correctly paired images detected three more empty events than proprioception. They added five false alarms and removed two. Four of the five new false alarms involved cream cheese. The threshold-centered rank AUROC was 0.913 for DINOv2, 0.703 for proprioception, and 0.484 for permuted images on this alarm-selected cohort. This ranking analysis does not choose a new threshold. The visual arm exceeded the limit of four incorrect alarms. The proprioceptive readout passed its observation gate, but the original fallback changed zero task outcomes even with correct event selection. There are no newly deployed identity-policy scores. [Verified transfer](clean_carry_identity/transfer/verified.json) · [Exact fallback comparison](verified_empty_return/verified.json)

## Where an identity signal can affect the current controller

We separately read 831 checked carry instants from 138 exposed development action tapes. The intended object was in recent bilateral contact at 737 instants. No instant had evidence of sustained bilateral contact with a different task object while the intended object was absent. Of 94 instants without either type of contact, two already met the intended object's goal. The other 92 fell in 16 distinct cases. Those are the same 16 cases with physically correct first alarms. Thirteen failed under the frozen controller. No additional failing episode would have been covered by a perfect emptiness detector at these eligible instants. Returning immediately at the already identified first alarm changed zero outcomes. These measurements delimit the current window and measured contacts, while leaving wrong-object failure possible elsewhere. [Physical replay data](alarm_physics_verified.json) · [Observed action comparison](verified_empty_return/verified.json)
