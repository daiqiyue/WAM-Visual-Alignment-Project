# v7: C0 warm-start residual multi-depth alignment

Independent of the v6 scratch-head experiment, which remains preserved.
Frozen-head diagnostics found that v6 uses vision but has much larger sampled
action error than the released C0; extra sampling steps did not fix that gap.

Retain C0's native BF16 action base, normalized action/state protocol and four
sampling steps. Train rank8 action/video attentionLoRA and eight residual
readout adapters. Each action cross-attention layer reads H17 plus a trainable
2048→128→2048 residual from its corresponding Cosmos post-block depth
[0,4,8,12,15,19,23,27]. Residual outputs initialize exactly zero; an actual GPU
native-memory and sampler parity assertion gates every arm before training.
This is a new residual adaptation, not original AGRA or a random action head.

Three matched arms: warm_baseline, warm_dinov2, warm_theia. Teacher patches
supervise actual action-path H8 at offsets0/2 and both views, only through loss.
Native action/videoFM objectives are retained; alignment weight.1, all trainable
parameters LR1e-5. Same LIBERO10 episode split/sampler and fixed20 validation
windows as v6. C0 saw libero_all. No exposed final scores select parameters.

Initial run:64 updates per arm, exact next-update restore and real four-step
sampling checks, at most30 allocated H100 minutes. Source/protocol record:
evidence/plan.json. Slurm job6854579 was observed RUNNING; actual outcomes are
under outputs/smoke64_attempt0/*/seed0/status.json. Running is not completion.
Checkpoint saves reuse v6 shared-storage routing. Code/logs remain personal.
The snapshot above is historical. Matched2000 training and120 development trials
are now completed. Start with completed_findings.md for current losses, control
results, case-level evidence and the Theia/S-VAM continuation decision.
