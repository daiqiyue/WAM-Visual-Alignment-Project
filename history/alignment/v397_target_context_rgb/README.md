# Target and surrounding RGB in background failures

The archived v184 background trials show that 21 of 27 failures moved no task-relevant object by 2 cm. Replacing the two cameras' current latent slots helped the frozen first-four-step action at matched states. This study checks where the upstream RGB dependency lies. [Archived contact analysis](../v208_query_free_background_mechanics/README.md) · [Existing latent decomposition](../v330_current_background_components/README.md)

The fixed 40 background cases and their 20 clean counterparts are replayed at 16 and 32 steps before the original clean grip. The study includes all 24 historical shared background failures. The original physical state, proprioception, both wrist-camera projections, and the wrist silhouette must match the existing records. The intervention happens at the same camera coordinates before any video encoding.

- Match the original background and full clean RGB actions exactly.
- Restore only the currently visible object silhouette in the wrist RGB, or an equal number of nearest pixels outside the silhouette.
- Restore the full wrist complement, the full wrist image, or the full external image separately. External whole-view substitution is reported separately because its camera geometry may differ.

All edited conditions use the same v184 policy and generator seeds. The target and neighboring controls match pixel counts. Actual RGB changes can differ. The combined clean images and segmentation are privileged diagnostic references, with no training or deployment use. Temporary replay images stay on the allocated node. These are frozen action measurements, with no new scored policy executions. 

Slurm accepted CPU lock `7242599`, H100 shards `7242600` and `7242601`, and the dependent audit `7242602`. The initial renderer calls stopped before any policy action because the upstream shard keys are strings. The source, logs and original plan are preserved. The corrected source used the same cases, views, seeds and metrics. Both recovery H100 shards `7242695` and `7242696` and independent CPU audit `7242697` completed. Each H100 shard used 441 allocation seconds. The result includes 60 byte-matched renderer receipts and exact original background/clean actions in all 80 observations. [Recovery submission](recovery_submission.tsv) · [Initial failure records](attempt_7242600_7242601) · [Independent audit](verified.json)

| Steps before clean grasp | Original background | Target only | Equal-area nearby context | All wrist pixels outside target | Whole wrist | Whole external |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0.07096 | 0.07294 | 0.08008 | 0.03954 | 0.04164 | 0.06451 |
| 32 | 0.11082 | 0.11107 | 0.11094 | 0.05469 | 0.05651 | 0.08054 |

Each cell is the median first-four-step XYZ command RMS from the matched clean command. Keeping the perturbed target appearance while restoring the full wrist complement reduced this error in 35/40 and 37/40 cases. Among the 24 historically shared background failures, the corresponding counts were 20/24 and 23/24. The median signed recovery along the clean command change was 75.1% and 77.1% on those 24 cases. Restoring the target alone changed a median of 80 and 58 actual RGB pixels across the full sample, while equal-area surrounding masks changed 2,712 and 2,050. Both target-versus-nearby task intervals included zero. The experiment supports a contribution of surrounding wrist appearance for these perturbations. It cannot rank equally strong changes in target and context, and uses privileged clean pixels at matched physical states. It generated no scored rollouts. [Per-case direction and changed pixels](action_direction_readback.json)
