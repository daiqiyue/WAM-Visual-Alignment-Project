# v8: visual perturbation consistency on action-read memory

Decision source: ../v7/completed_findings.md. The2000-step warm-start teacher
experiments fit their targets but have identical one-case OOD gains plus one-case
clean losses, no background gain, and do not meet the user goal.
Released C0 saw libero_all; this branch's post-training physical episodes use only
the frozen LIBERO10 training split, with independent validation episodes.

One new mechanism, two matched conditions: augmentation_only vs memory_consistency.
Both independently initialize the same zero-residual C0 warm-start architecture,
use half clean and half augmented native actionFM, and the unchanged clean videoFM.
Use LR1e-5, rank8 action/videoLoRA and the same eight residual readouts. No teacher,
action head, learning rate or inference protocol is replaced. The extra term is
0.1 times relative squared error between augmented action-read memories and
detached clean memories from the current student. This is self-consistency, not a
frozen-teacher distillation method or an original AGRA/S-VAM reproduction.

Current images receive independent per-view photometric gain/contrast/channel-gain
and Gaussian noise via a local deterministic generator. No crop, warp, camera
reorder, proprio or instruction change; future labels are never augmentation inputs.
These are synthetic training perturbations, not LIBERO-Plus environments; task-color
semantics under photometric changes remain a limitation. They do not exactly model
background texture changes. Matching clean/augmented targets assumes action labels
are preserved. Both arms receive precisely the same synthetic inputs.

Same current physical state, same future initial noise and sampling timestep; all
eight actual784x2048 action memories are aligned token-for-token, including current
and future-noise positions. Future real frames are allowed only in native videoFM.
Target is stop-gradient; no teacher state, simulator future or future action enters
the inference path. Clean and augmented actionFM use identical noise.

First stage only:64 updates per arm, fixed20-window clean/augmented validation,
exact initial native parity, actual future-noise equality/gradient tests, exact
next-update checkpoint restore and4-step action sampling. One H100 allocation up
to30minutes, measured before any larger pilot. No new rollout or final test.
Smoke target identity/protocol is locked in evidence/smoke_plan.json before launch.
An auxiliary gradient test passing or a lower consistency loss is not OOD benefit.
Checkpoints/assets use existing team-shared storage, code/logs remain personal.

Current:paired64 smoke and fixed4-window parameter-gradient diagnostic completed.
Actual auxiliary/main representation gradient ratio at weight.1 has median11.7%,
so retain the preset weight. Matched2000-update job6857263 starts independently
fromC0 after real CPU correctness/cost gates, no smoke inheritance. Conditional80
old-development trials require completed checkpoints and exact restore. No v8
closed-loop outcome exists yet. Latest state:STATUS.md.

Reserved future assessment:evidence/heldout_protocol.json has20clean/120OOD cases,
not executed or used for development.116OOD trials use58 new variant names;
four use exposed variants in one exhausted lighting stratum at init indices7/8.
Scope:three LIBERO10/Long categories, not full Plus. Future final execution still
requires configuration/candidate lock; metadata reservation submits no formal test.

Latest partial loss plot/report:training_report.md and figures/validation_loss.png.
The1000-step augmentation-only measurement improves augmentedFM while worsening
cleanFM; no control rate is inferred. No v8 rollout is completed yet. MemoryMSE
is monitored for both arms; its optimization weight is0 in the augmentation-only
control and.1 in the consistency arm. Video/source diagnosis:previous_video_findings.md.
