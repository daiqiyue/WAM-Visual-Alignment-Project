# 5,000-step continuation and branch decision — 2026-11-07

This is a read-only evidence review: no new training, rollout, or checkpoint
selection was initiated for this request. Existing v3/v4/v5 results are unchanged.

## Completed continuation

The v6 randomly initialized, multi-depth action-head **unaligned baseline** was
continued from step500 to total step5000 (4500 additional optimizer updates).
Training job6843048 completed, exit0:0,6778 allocated H100 GPU-seconds. Exact
next-update restoration and native sampling checks passed. The locked checkpoint
SHA256 is cac38f9c60a6f7a0831c1d8397eb16022d570233f48b91c813393934078dbc19.

The subsequent fixed four-task clean evaluation job6845044 completed, exit0:0,
617 GPU-seconds: **0/4 successes**. All four trials reached the genuine520-step
limit; they were not infrastructure errors. This is a four-task diagnostic subset,
not a ten-task clean benchmark. No corresponding5000-step OOD result exists.

|Total updates|Validation action FM loss|
|---:|---:|
|0|1.174689|
|250|0.512465|
|500|0.334874|
|1000|0.403170|
|2000|0.250083|
|2500|0.295299|
|3500|0.177600|
|5000|0.134047|

Last100 training-update mean: actionFM0.154672, videoFM0.075556. Training and
validation use different samples/noise; their values are not interchangeable.
Validation comprises20 fixed windows from10 episode-disjoint validation episodes.
Late improvement does not establish convergence or closed-loop adequacy.

Measured curves:
- ../v6/figures/adequacy_validation_loss.png
- ../v6/figures/adequacy_training_loss.png

## Theia: separate warm-start experiment

The scratch-head Theia arm has500 updates; the latest **separate C0 warm-start**
Theia arm has2000 updates, not5000. The latter independently starts from C0 and
uses action/video LoRA and multi-depth residual readers. All three warm-start
arms completed2000 updates and120 valid development trials in total.

|2000-step warm-start model|Clean|Lighting|Background|Sensor|OOD total|
|---|---:|---:|---:|---:|---:|
|Matched no-alignment baseline|10/10|8/10|4/10|3/10|15/30|
|DINOv2 alignment|9/10|8/10|4/10|4/10|16/30|
|Theia alignment|9/10|8/10|4/10|4/10|16/30|

Theia validation alignment1-cosine:0.993182→0.649084→0.544714 at0/1000/2000.
ActionFM:0.00189449→0.00190199→0.00195108. Both teacher arms gain exactly the
same one sensor case and lose the same one clean case. Background results do not
improve. These are single-seed, exposed development subsets, not fullLIBERO-Plus
or new independent final results. Different teacher losses must not be ranked
directly. **Decision: do not extend the unchanged Theia recipe now.** The teacher
is still learning, but there is no credible additional control benefit motivating
longer training of this recipe.

Curves: ../v7/figures/warm_validation_loss.png and warm_training_loss.png.
Case-level evidence: ../v7/closedloop_by_case.csv and closedloop_paired_cases.csv.

## S-VAM: distinguish old trained model from new interface smoke

The new scratch-head S-VAM-compatible branch and its structural control have only
64 smoke updates, not5000. The historical trained S-VAM has8000 independent
decoupler updates per seed and5000 action-adapter updates. No new continuation of
its distillation has run.

Historical seed0 future validation MSE at8000: semantic0.241483,
geometry0.439794. Over6000→8000 all three seeds still improve: semantic5.18–9.12%,
geometry5.25–6.80%. Therefore a distillation plateau is **not established**.

The completed v5 fixed20-case intervention gives historical S-VAM native
clean10/10, OOD5/10; its structural control gives10/10 and6/10. Repeating S-VAM's
predicted current features into future slots gives OOD6/10; reversing future time
gives7/10. These finite, exploratory interventions do not establish a net benefit
of the native future branch, and do not prove future features are useless.
They must not be pooled with the different v7 development case list.

**Decision: defer expansion of S-VAM.** Target prediction is learned and still
improving, but longer distillation alone lacks a demonstrated control rationale.
Retain the compatible interface and matched structural/frozen-video controls.
No50k distillation or extra action continuation is authorized by this review.

Historical measured curves: ../v5/figures/svam_learning_raw.png.
Sources: ../v5/learning_progress.md and ../v5/v5_findings.md.

## Other live work, kept separate

The v8 augmentation-only and memory-consistency arms both completed2000 updates.
Their80-trial evaluation job6858300 is running; CPU summary6858301 waits for it.
At this review, the augmentation arm has18/40 valid trials, including its entire
clean subset at9/10; the consistency arm has not started. No completed matched
OOD comparison is available. These arms are neither Theia nor S-VAM continuations.
The existing fixed evaluation should finish before choosing another training run.

Evidence entry points: ../v6/evidence/adequacy_progress.json,
../v6/evidence/adequacy_loss_snapshot.json, ../v7/training_validation_points.csv,
../v7/completed_findings.md, evidence/evaluation_gate.json. The released C0 saw
libero_all; our post-training data remain LIBERO-10 only.
