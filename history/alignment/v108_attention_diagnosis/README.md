# Frozen attention diagnosis of the stopped32-token interface

This is an extension of the existing interface diagnosis, with zero policy updates and zero simulator rollouts. The old trained none20k weights are read only. All additional training, including v107, remains held by the latest user instruction.

Use the same fixed20clean validation windows from the existing v68 protocol. Compare native H17 dense784, native per-time/per-view spatially pooled32, and learned32. Observe all8native cross-attention readers at all4sampling steps. Do not replace attention processors, change precision, rescale representations, or use teachers/future ground truth as policy inputs.

Diagnostics: action-query-only normalized entropy, effective token fraction, distance from uniform weights, tokenwise value variation, attention-weighted value minus uniform mean, and time/view attention masses. Save only scalar summaries, not full hidden states. Each hooked sampler must preserve seeded normalized actions and all RNG exactly. Reconstruct actual SDPA to a prelocked relative L2 tolerance0.01; reproduce old same-window FM to absolute1e-5. Independent CPU verification covers the full1920-row matrix.

CPU tests also check permutation and uniform duplication invariance of memory tokens in the actual vendored, reduced-width16-block actor. This is an architecture property, not evidence that spatial pooling preserves task information. Neither high attention entropy nor low tokenwise rank proves absence of visual information or causal task benefit.

Execution: CPU.sbatch admission/tests/capacity → GPU.sbatch frozen observation → verify.sbatch independent scalar aggregation. GPU and verification have not been submitted until their actual job receipts appear in jobs.json. Maximum new Shared reservation64MB; no model checkpoints, assets, public uploads, or old-result overwrites.

Raw methods are defined by plan.json after CPU admission. `findings.md` and completed.json appear only after real GPU and CPU completion. This is not new training, OOD evaluation, or an alignment result.

Grouping note: native784/pooled32 groups are current and future-noise latent slots. Learned32 groups are the predictor near/far future horizons. The raw `time_camera_mass` field indexes those route-specific groups; do not equate them across routes or claim RGB offset identity.

Completed entry: interpretation.md, completed_review.json, reader_summary.csv, window_summary.csv, memory_group_mass.csv. All five Slurm jobs are independently terminalCOMPLETED0:0; figure inspected by AI. Current Shared total396.317GB. Extra training remains held pending explicit human reply.
