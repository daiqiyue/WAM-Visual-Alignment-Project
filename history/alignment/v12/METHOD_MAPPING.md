v12固定1000步的60/60开发rollout已有效完成，30/30起点配对通过；readout clean10/10、OOD11/20，memory clean8/10、OOD10/20。OOD2增1退、净+5pp，任务描述性区间[-10,+20]pp，未接近clean或证明可信大幅收益。GPU6870164为TIMEOUT/3261秒，但全部结果已保存，CPU6870165完成5秒；统计guard失败/修复CPU6871568完成，旧错误与日志保留，无重跑。cohort实际17944GPU秒、保守17950，低于18000，未增加预算。入口alignment/v12/budget1000/completed_findings.md。以下为历史快照。

# v12 fidelity and intentional differences

Current executed comparison uses two fixed1000 checkpoints because measured
node throughput exceeded the original2000 time estimate. Both1000 parameters,
optimizer, coverage308episodes/999windows, C0 and initial head hashes were
actually CPU-verified. Neither2000 completion nor robustness is claimed.
Sixty new matched development trials are running under the original cumulative
5GPU-hour bound; source contracts/seed/reset checks are unchanged. Old memory
1000 was retained as step_01000_validation_locked.pt and is not a retrained or
2000-step substitute. Details: budget1000/progress.md.

The offline mean improvements at1000 are heterogeneous: only3/10 clean and
4/10 augmented validation episodes improve; descriptive intervals include0.
Independent raw-HDF5 provenance/kinematics probes are not policy changes and
do not establish any old normalization/time/representation implementation bug.

Parent v8: stop-gradient clean student eight video memories → augmented memories,
normalized per-token relative MSE. New method: the same formula/coefficient
on native cross-attention visual updates after output dropout, before residual
addition, eight layers, action tokens only. No new parameters or inference path.
Native action expert and bridge,8-action horizon,state placement,FP32 video
time,native BF16 action noise,normalization and four-step sampler stay intact.

Direct auxiliary gradient into action attention LoRA is intentional and differs
from video-memory alignment; gradients and loss magnitudes must be measured,
not assumed comparable across spaces. Targets are moving detached student
readouts, not frozen semantic teacher features. During FM they condition on the
existing noisy supervised actions; at execution only observations/noise/state
enter. No real-future feature or clean-branch target is supplied to inference.

No claim of paper-complete Robust-WAM/S-VAM/AGRA reproduction. Existing native
future latent tokens remain; current-only RGB is not absence of future slots.
CPU tests and GPU gradients/restore/sampling have separate completion evidence.

Actual smoke6869704 completed359 GPU seconds: both auxiliary-only video-LoRA
and native action-LoRA gradients nonzero (72 and30 parameter tensors on the
first sampled window). Weighted auxiliary/(0.5action) H17 gradient norm ratio
1.26717 on that window. This differs materially from weak teacher alignment;
unchanged numerical coefficient0.1 does not imply matched gradient strength.
No robustness claim follows from this diagnostic. Full2000 is running; no
closed-loop result yet. Cases and policy sources are frozen before outcomes.
