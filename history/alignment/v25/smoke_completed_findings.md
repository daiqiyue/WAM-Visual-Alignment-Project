# v25: actual Cosmos correctness tests completed

Both independent H100 tests completed successfully: zero-GRL6939830 (414 allocated GPU seconds), positive-GRL6939831 (417s). CPU admission6939832 completed. Total831 GPU seconds, including startup, staging, actual updates, validation and restoration probes; this is not full-training cost.

The zero-GRL run exactly reproduced all336 old-policy tensors, policy optimizer state, RNG state, all16 old training records and native four-step action sampling. Its auxiliary classifier trained separately on detached pooled memories, without changing policy clipping. This qualifies reuse of the already completed matched augmentation-only baseline.

Positive-GRL actual first-update gradients reached72 nonzero video-LoRA tensors and16 reader tensors; direct domain-loss gradients to native action-LoRA were absent as designed. Not every trainable LoRA tensor must have nonzero gradients at zero-adapter initialization. The feature-gradient cosine versus the expected negative scaled classifier gradient was0.999979, with0.649% relative BF16 error; classifier-gradient signs were exactly ordinary. Same action noise/time and the original routed depths were verified.

Both runs saved all342 trainable tensors and both optimizer states, restored RNG, and reproduced the next update/optimizer/parameters exactly. The two next-update probes are rolled back and are not counted as additional retained training steps. Removing the six classifier tensors left native action sampling bit-exact. The initial20-window validation and same-noise hidden repeat matched old C0; real future RGB remains restricted to the original video objective.

Each run retains16 policy updates from16 training episodes/windows. These tests demonstrate implementation correctness, not training adequacy, robustness or a learned domain invariant representation. No new closed-loop success rate exists for v25 yet.

Independent fresh-C0 fixed5000 training has been submitted as6940025, with full-state CPU admission6940026 and later40-case evaluation dispatch6940027. Actual16-step median update cost=1.465 seconds; a rough5000 estimate including600 seconds overhead is2.20 GPU-hours, not measured final cost. The Slurm wall limit is4 hours, within the16-hour partition limit; no user GPU-hour soft cap applies.

The matched reference starts, all80 old result artifacts and start-guard tests passed actual CPU evaluation qualification6939959. Full evaluation source SHA is b4bec05ef5088b21666a569fb19fd7b4b6c4cf658f09508167647d3802250440. Cases and5000 endpoint were fixed before v25 control results; original exposed development only, not v3 final or reserved140.

Primary mathematics: Ganin et al., [JMLR2016](https://jmlr.org/papers/v17/15-239.html). This is source clean/augmentation domain generalization, not a reproduction of unlabeled target-domain adaptation. Official example code has not been audited. The pooled-memory domain head, fixed ramp, action regression and separate clipping are explicit adaptations.

Overall project goal remains active. No improvement is claimed before paired control results and, if warranted, replication.
