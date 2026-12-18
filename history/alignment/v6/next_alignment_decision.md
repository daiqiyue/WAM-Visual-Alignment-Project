# Baseline adequacy result and next alignment decision

The baseline continuation completed5000 updates (job6843048,6778 allocated GPU
seconds), passed exact next-update restore, and completed four locked clean
rollouts (job6845044,617 GPU seconds). All four were valid520-step failures.
Validation actionFM:500=.334874;1000=.403170;2000=.250083;
2500=.295299;3500=.177600;5000=.134047. Validation improved late; this does
not establish convergence or adequate closed-loop control.

The target remains a substantial improvement of corresponding LIBERO-Plus OOD
control toward clean performance, without lowering clean performance or using
exposed final outcomes for configuration selection. That target is not achieved.

Next: diagnose the action-learning bottleneck using frozen C0 and the locked
fresh-head500/5000 checkpoints on the same20 validation windows. Compare sampled
action errors, gripper accuracy, visual-conditioning sensitivity, and native4
versus16 denoising steps. The16-step path is a diagnostic intervention, not a
change to the historical action protocol or a new closed-loop result. No true
future observation/action enters policy conditioning; labels are metric-only.

Theia and S-VAM expansion remains pending this evidence. S-VAM will require a
matched frozen-video control. Preserve all old code, checkpoints and failures.
Any later alignment experiment must retain comparable training budgets and
separate training augmentation from alignment loss in its controls. Lock new
evaluation cases before results and reserve unseen cases for final verification.

Execution: frozen-head diagnostic Slurm job6854248 was submitted and verified
RUNNING on one H100 at compute-node, with a30-minute maximum allocation.
It computes180 metric rows (3 checkpoints x20 windows x3 conditions), with no
optimizer updates or additional simulator rollouts. Status is tracked separately
in outputs/head_diagnostic_attempt0/status.json. Running is not completion.

Completed diagnostic update: job6854248 COMPLETED in644 allocated GPU seconds;
all180 rows exist. Native4 motion MSE: C0=.000270; scratch500=.215694;
scratch5000=.055179. Gripper accuracy:100%,68.75%,94.375%, respectively.
For scratch5000, zeroing visual memory raises motionMSE to.127631 and lowers
gripper accuracy to66.25%;16 sampling steps yieldMSE=.071298, not an improvement
over native4. Thus the new head uses visual conditioning, while remaining much
less accurate than C0 on these20 diagnostic windows. No evidence supports a
16-step sampler change. C0 has libero_all pretraining exposure; this comparison
is not an independent generalization result. Zero-memory is out of distribution.

Next experiment decision: preserve the strong released action initialization in
a SEPARATE warm-start alignment branch, with matched no-alignment control.
Retain multi-depth action access using zero-initialized residual adapters around
the nativeH17 memory; check initial action parity withC0 before training. Compare
Theia and DINOv2 at the same action/videoLoRA scope and update budget. A new
branch is not the previous scratch-head experiment or originalAGRA reproduction.
No warm-start training has been submitted yet. The random-head route and its
failures remain preserved. S-VAM needs its own matched frozen-video control.
Raw diagnostics: head_diagnostic_summary.csv and outputs/head_diagnostic_attempt0.
