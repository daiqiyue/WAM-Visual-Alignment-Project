# Canonical-current observation diagnostic: corrected completion

The renderer bug was real: copying MuJoCo data did not copy the model-level alpha used to display the stove burner. The repair copies only the declared semantic visibility alpha at the native sensor time, retains source observations/RNG/physics, and restores the canonical model afterward. Old formal/training/native-policy results are unaffected and preserved.

Independent GPU replay qualification passed. A full20-trajectory replay audit identified exactly four pixel-affected canonical branches (task2 and8 for each of two models); the other16 canonical branches are pixel-identical in the legacy-versus-fixed replay. Direct old per-replan raw-pixel hashes beyond128 are unavailable, so reuse additionally relies on exact no-op code, all physical replay states and original branch128 input equality. This limitation remains explicit.

The four corrected neural rollouts completed (GPU6939567:275s;6939568:301s), followed by CPU admission6939569 and fixed video sheets6939570. All four succeeded. Actual AI viewing covered all four sheets, with no human review or complete-video playback. Original40 trials, qualification failures and source snapshots are preserved.

| Locked policy | Native OOD | Corrected canonical-current | Canonical-only success | Native-only success |
|---|---:|---:|---:|---:|
| Uniform Memory |7/10|8/10|1|0|
| Velocity consistency |6/10|8/10|2|0|

These are conditional continuations after128 recorded commands, one exposed background case per task. Each model uses its own earlier trajectory and therefore its own branch state. The canonical input is privileged simulator current RGB, not a deployable alignment method or an unseen evaluation. The outcome totals did not change after repair. Background removal rescued only a few cases; both policies still fail tasks7 and9 under both inputs. This does not establish irrecoverability or the cause of remaining failures.

New corrective neural rollouts:4; reused valid trials:36; new training updates:0; new formal results:0. Corrected rows and provenance are in correction1/evidence/corrected_by_case.csv. Total renderer/conditional diagnostic GPU allocation:5220 seconds (1.450 GPU-hours), including failed qualifications, audit and correction, with shared/reference work counted once. Earlier v24 training and native-stage prediction diagnostics are separate.

Next: test augmentation-domain adversarial alignment independently from C0, with matched augmentation-only control and real-model correctness tests. This diagnostic itself supplies no new trained-policy benefit. Overall goal remains active.
