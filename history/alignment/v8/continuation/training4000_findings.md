# Matched4000 continuation: completed training, control evaluation running

Both v8 arms independently restored their OWN original2000-step checkpoint and completed2000 additional optimizer updates, total4000 each. Discarded2016 smoke weights were not inherited. TrainingSlurm6859750 isCOMPLETED/exit0:0,9832 allocatedH100 GPU-seconds (2.7311GPU-hours),0restarts. The unchanged recipe uses warmC0 action initialization, action/videoLoRA and the existing eight-depth residual memory reader; this is neither the scratch-head5000 run nor aTheia/S-VAM continuation.

CPU completion gate6860016 completed80seconds and independently checked both finite parameter/optimizer payloads, initialization, exact sources/snapshots, coverage, episode separation, paired sample sequence, and exact16-update reproduction against the verified smoke. Both model components passed exact next-update restoration (parameter and loss differences0) and repeated native4-step action sampling, shape8x7.

Each arm covers308 eligibleLIBERO-10 training episodes and3926 distinct training windows over4000 updates. The fixed20 validation windows come from10 episode-disjoint validation episodes. C0 was published afterlibero_all exposure; this is not independent pretraining generalization. No inherited validation episode was added to training.

|Validation metric at4000|Control|Consistency|Relative difference|Lower-loss task episodes|
|---|---:|---:|---:|---:|
|action_loss|0.00303322|0.00303522|+0.07%|5/10|
|augmented_action_loss|0.02378035|0.02302176|-3.19%|7/10|
|alignment_loss|0.10376687|0.08712496|-16.04%|10/10|

All7 predeclared stages per model (0,1000,2000,2500,3000,3500,4000) are retained, with actual markers only. CPU6860017 completed23seconds and produced14 validation measurements plus raw training dots; CPU6861152 completed1second and verified exact paired validation identities/order at every stage. The inherited2000 prefix is counted once, and smoke updates are excluded.

The consistency objective lowers memory relativeMSE across10/10 task episodes, but clean actionFM is essentially equal in aggregate and augmented actionFM is only3.19% lower. CleanFM remains above initialC0. Each model supplies its own detached clean-student memory target; this is not a shared frozen semantic target. This is target learning/offline progress, not convergence or proof of control robustness.

## Fixed development evaluation

The passed gate locked both4000 checkpoint hashes and42 policy/evaluator source files into plan001964e006b55adeded4c9fc4ebc39528d4c7a2a300fced9cc7b63ff516df698. NewSlurm6862106 isRUNNING; dependentCPU6862107 will analyze results and cross-stage pairing after its actual terminal state. No new success rate is reported here.

There are40 unchanged exposed development cases per model (10clean+30LIBERO-Plus perturbations),80 new rollouts maximum, one training seed. This is aLIBERO-10/Long corresponding subset, not fullLIBERO-Plus, v3final, or the reserved140 heldout cases. The native sampler, initialization/state/RNG reset contract, normalization, and replanning are unchanged. Genuine520-step policy failures are not retried. Cross-budget comparison reuses80 completed2000 outcomes without rerunning them; extra-training changes are not attributed to alignment alone.

Resource accounting:604 actual recovery-smoke GPU-seconds (enclosingTIMEOUT retained)+9832 actual training+5400 maximum evaluation=15836GPU-seconds (4.3989hours maximum for this incremental cohort), below the locked17704 cap. The older2000 cohort11536GPU-seconds is separate, not erased or reset. Evaluation actual cost remains pending; CPU costs are separate.

No newTheia/S-VAM expansion or heldout/multiseed evaluation is launched. The objective of credibleOOD performance close to retained clean performance remains unproven. The next decision waits for the already-running paired control results.

## Locked checkpoints

- augmentation_only: SHA256 `31cf3d1a9d44e2955af12e1b1fd8fb2f37c43db844efbb992ffa8a40263c9bee`; shared path `/path/to/shared/checkpoints/cosmos_visual_alignment/alignment/v8/outputs/continuation4000_attempt0/augmentation_only/seed0/step_04000_locked.pt`.
- memory_consistency: SHA256 `4c7b5e93570dfa5ac9bf7f05b41afbdebf4135b4836db66eac732e4ccb0dcbff`; shared path `/path/to/shared/checkpoints/cosmos_visual_alignment/alignment/v8/outputs/continuation4000_attempt0/memory_consistency/seed0/step_04000_locked.pt`.

Evidence entry points: evidence/completed_training_audit.json, evidence/control4000_plan.json, evidence/training_accounting.json, evidence/evaluation_gate.json and paired_validation.md. Final loss snapshots: figures/validation_loss_matched4000.png and figures/training_loss_matched4000.png. Historical2000 reports and allv3/v4/v5 results remain unchanged.
