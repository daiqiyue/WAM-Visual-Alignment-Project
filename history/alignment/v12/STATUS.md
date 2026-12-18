v12固定1000步的60/60开发rollout已有效完成，30/30起点配对通过；readout clean10/10、OOD11/20，memory clean8/10、OOD10/20。OOD2增1退、净+5pp，任务描述性区间[-10,+20]pp，未接近clean或证明可信大幅收益。GPU6870164为TIMEOUT/3261秒，但全部结果已保存，CPU6870165完成5秒；统计guard失败/修复CPU6871568完成，旧错误与日志保留，无重跑。cohort实际17944GPU秒、保守17950，低于18000，未增加预算。入口alignment/v12/budget1000/completed_findings.md。以下为历史快照。

# v12 actual status

Latest actual protocol: budget1000/progress.md. Original2000 job6869745 was
CANCELLED for measured cost after durable fixed1000 checkpoint/validation;
2587 allocated GPU seconds, not2000-step completion. CPU6870147 completed87s
and validated matched1000 C0/head initialization,308 episodes/999 windows,
finite parameters/optimizer and equal parameter shapes for old memory and new
readout methods. Both actual1000 checkpoints are pinned; old memory uses
step_01000_validation_locked.pt. No control model was retrained.

New paired development evaluation6870164 is RUNNING on H100011-13-0,2 models
times30 pre-fixed cases,54-minute cap; CPU6870165 awaits completion. Memory
actual CUDA restoration and IPC repeat-inference passed, full pairing still
pending. No complete new success-rate comparison yet. This protocol keeps the
existing18000-second cumulative bound; maximum17923seconds including prior
failure/repair costs. Original2k evaluator gate6869749 was cancelled unused.

Actual fixed1000 validation means: readout clean/aug FM2.13%/11.54% lower than
matched memory, but only3/10 and4/10 episodes improve. Both descriptive episode
resampling intervals include0; no uniform offline or OOD gain established.
CPU curves6870324 completed10s; validation paired analysis completed without
GPU. Independent raw-data CPU audit found an action-source match, not an exact
converted-state/RGB join; no counterfactual training pairs were admitted.

Earlier execution snapshots:

CPU loss plotting6869794 COMPLETED/0:0 in18 seconds. Figure
evaluation/figures/loss_partial0148.png contains148 actual new updates and only
the available0-step new validation point;1000/2000 validation remain unavailable.
The assistant visually inspected the figure, not a human review. Training6869745
was last verified RUNNING with160 committed updates; CPU terminal gate6869749
remains PENDING. No new closed-loop score and no budget increase applied.

Latest actual: smoke6869704 COMPLETED/0:0 in359 GPU seconds;16 updates, initial
20-window action validation parity, nonzero auxiliary action/video LoRA gradients,
exact parameter/all-loss restore and repeated native inference passed. Full2000
job6869745 independently started from C0 and is RUNNING. CPU audit at131 committed
updates verified131 training episodes/windows, full old-control sample order,
future-valid/video-update pattern, exact16-step smoke prefix and111 source files
plus actual snapshots. New success rate unavailable. CPU terminal gate6869749
is PENDING after training; real RUNNING rejection was executed before torch.
Eleven evaluation-pipeline sources are frozen; no new rollout has started.

Actual node timing at99 updates: recent30 median2.08775s versus smoke about1.44s;
update-only forecast4471.8s already exceeds current4200s allocation cap. A budget
clarification is pending: retain current cumulative18000 GPU-second cap or allow
19800 seconds to retain2000 plus40 cases. No increase or case revision has been
applied without an answer. Current job still respects its original70-minute cap.
CPU loss-plot job6869794 submitted independently; not counted completed yet.
Evidence: smoke_findings.md, evidence/pilot_admission.json,
evidence/live_cost_0099.json, evidence/training_prefix_0131.json.

Earlier execution snapshot:

CPU native-head job6869672 COMPLETED/0:0 in145 CPU wall seconds. Actual native
DiT-B inner dimension768, nine original tokens, trailing eight action reads;
loss/RNG/positions unchanged, all eight memory gradients nonzero, clean target
gradient absent, exception cleanup and repeated native inference passed.
111 sources and40/30 metadata-only evaluation lists frozen under plan
eaa0ff495b58579ff9bdb7b130c425bc94d4e0c46d8b879ae4e52416914dc843.
Actual login entry rejected GPU work before torch import. H100 smoke6869704
verified RUNNING on compute-node, cap720seconds; source/allocation guard
passed. No completed16-update/GPU-gradient/restore result yet. Full2000 and new
rollouts have not been admitted or submitted; new success rate unavailable.
The objective remains unmet: no credible OOD-near-clean result exists.
Next finish this same bounded GPU smoke and admit full training/evaluation only
if actual gradient/restore/initial-loss parity and measured total cost pass.

Previous goal turn: progress (completed raw-evidence review, corrected completed
readout accounting349 seconds, real loss figures and branch decision). This
turn tests an independent alignment site, not unchanged Theia/S-VAM extension.
