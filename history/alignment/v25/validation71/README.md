# v25: fixed endpoint validation over all71 validation episodes

Execution entry: `revision2/`. The original attempt and `revision1/` are preserved failed CPU preflights, not model results. No GPU computation or policy rollout was submitted by either failed preflight.

Both independent seed0 DANN policies use their already-fixed5,000-update endpoint. This extension reuses the existing142-window/71-episode validation protocol, native observations, optical cache, indices and noise rules. The old augmentation and Uniform Memory endpoint results are read-only references. No new training, rendering or policy trajectory is needed. This is post-training validation; the released C0 previously saw `libero_all`.

The unchanged qualified native142 validator measures clean/photometric/background/official-optical action FM, video FM, own-clean memory discrepancy and common frozen-C0 memory diagnostics. Descriptive memory MSE is not the DANN training objective. The classifier is removed through the same qualified deployment loader as rollout: all342 checkpoint tensors are verified, then its six tensors are removed. A comparison-only payload view exposes the336 deployed tensors to the native validator; the checkpoint is never changed.

Admission requires exact reproduction of every original20-window common per-sample scalar and recomputed mean, unchanged policy values, RNG, module modes, hooks and parameter identities/versions. The extra domain CE/accuracy fields from original20 logs are not remeasured or claimed to pass142 parity. Keep142 aggregates separate from20-window learning curves. Report every window and both control comparisons, regardless of outcome.

The two5000 endpoints and reported metric list are locked together in `revision2/evidence/offline_plan.json` before either new result. GPU jobs are submitted only after actual full training and CPU admission for the corresponding arm. Their result status is not implied by this README or by a queued dependency.

Failed qualification evidence:

- CPU6941997: new generic compact-JSON signed-plan checker was incorrectly applied to a legacy standard-spacing protocol without a source map. The old protocol is preserved; revision1 checks its actual identity convention. Its whole-file SHA remains protected by the inherited source contract.
- CPU6942034: the future-independence proof was incorrectly addressed as a nested cache-admission key. It is the existing standalone `optical_lookup_future_independence.json`; revision2 reads that proof, matching the qualified v23 loader. No metrics or endpoint selection changed.

These are new orchestration compatibility mistakes, not evidence that a trained policy or old result was wrong. Exact errors, source hashes and CPU job records are retained in the attempted directories. No formal/reserved evaluation is used here.
