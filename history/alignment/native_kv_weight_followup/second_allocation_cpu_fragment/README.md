# Second-allocation CPU fragment — 2026-11-24T08:33:45.249859+00:00

Only existing pending job7273785 was changed from6 to4 allocated CPUs, per-task CPUs and per-node minimum. It already holds the saved2500-step checkpoint and hasRestarts1. Accountece, coe-gpu/coe-ice, oneH100,96G and75–90min remain. No extra GPU job, hold, requeue, priority change or other-project change was made.

Fresh node010-15 showed60/64 CPUs and7/8H100 allocated, so this request can also fit that4CPU counter combination; instantaneous availability does not guarantee a scheduler time window or start. It is not pinned to that node. Earlier6CPU observation/decision remains historical evidence.

Scientific source83 remains byte-identical, including the originalSBATCH declaration6CPU. ActualSlurm resource override and allocation logs record the difference. Torch/OMP thread count stays8, as the unchanged code explicitly sets it. No model, teacher, loss, precision, LR, seeds, action normalization, sample order or endpoints change. The previous4-vs8-CPU evaluation fixture is only one action chunk, not proof of full training equivalence.

The existing unchanged worker must load full parameters/AdamW/RNG, reproduce physical actions and compare actual update12501 and complete training-state digest exactly against the saved discarded probe before proceeding. That actual cross-allocation acceptance is pending. A mismatch is a real failed acceptance, with no automatic tolerance relaxation or policy rerun. Training time and numerical behavior will be reported from actual receipts; no speedup is presumed.

[Admission and exact guards](admission.json) · [Actual accepted resource update](actual_update.json) · [Saved boundary evidence](../progress_readback/first2500_saved.json).
