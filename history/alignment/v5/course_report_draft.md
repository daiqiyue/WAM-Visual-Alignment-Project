# Visual Representation Supervision for a Cosmos Video–Action Model under Visual Distribution Shift

**Course report draft.** All experiments below are executed unless explicitly marked planned/not run. The models are Cosmos adaptations, not full reproductions of the original S-VAM, Robust-WAM or AGRA systems.

## Abstract

We study whether semantic or geometric supervision improves visual robustness of a released Cosmos-Predict2.5-2B/DiT4DiT robot policy. Seven configurations were independently adapted from a common initialization with three training seeds, yielding 21 trained policies and 3278 valid historical formal episodes including a single initialization reference. AGRA provides the strongest limited positive signal: a 4.07 percentage-point gain in task/category macro success over continued training, but not broad multiplicity-confirmed significance or a stable advantage over the frozen-video control. S-VAM learns self-generated representation targets, while its extra OOD control benefit remains unconfirmed. A subsequent 20-case, single-seed development ablation obtained S-VAM native/repeat-current/reverse-time successes of 15/16/17 out of 20; the same-structure control obtained 16/15/16 out of 20. We report paired outcomes rather than equating changed actions with improved control. Recovered learning curves still improve from 6000 to 8000 distillation updates, so convergence is not established.

## 1. Question and experimental scope

The central question is whether visual representation supervision transfers to reliable closed-loop control under visual changes, rather than merely reducing a representation loss. We retain the released action DiT and its future-feature interface to avoid attributing an interface repair to alignment. The common initialization C0 is a released LIBERO-adapted checkpoint that previously saw `libero_all`; our new post-training uses only LIBERO-10. This pretraining history prevents claims of task-level novelty.

The historical formal evaluation uses a fixed Long visual subset of LIBERO-Plus, not the complete benchmark: 50 new clean initializations, 10 exposed paired-clean references and 89 visual variants per policy. Variants comprise 29 lighting, 30 background and 30 sensor-noise cases over 10 tasks. Later v4/v5 diagnostics use already-exposed data and old development cases. They do not restore the independence of the historical final set for a new method.

## 2. Methods and matched controls

All 21 trained policies start independently from the same C0. Continued and frozen-video baselines distinguish alignment from freeze scope. The principal action architecture is unchanged. Every method has its own rank 8 Q/V action LoRA trained for 5000 optimizer updates; original BF16 action-head base weights remain frozen. Thus these are matched parameter-efficient adaptations, not complete fresh or full-parameter action-expert training. Intermediate jointly trained video/action checkpoints already contain corresponding adapters; they are not separate encoder-only models with a shared unchanged head.

S-VAM extracts a one-step hidden representation and continues the same initial-noise trajectory to a 20-step generated video. Frozen DINOv2 and Depth Anything 3 provide semantic and geometric targets from that generated video. Lightweight, independently parameterized decouplers learn these targets with current-observation teacher references. We freeze video and trained decouplers, then adapt fusion/action LoRA. A same-structure control retains the architecture and online references but uses an untrained decoder. Cosmos uses two latent time groups/two cameras rather than the original SVD temporal volume; our explicit spatial/temporal lifting and 64-query residual fusion are adaptations.

Robust-WAM adds retained future queries at the original corresponding action positions. Real future DINOv3 CLS targets enter only the auxiliary loss; they never become query inputs. AGRA aligns post-block 8 video tokens to DINOv2 patches from the first RGB in each latent time group, offsets 0 and 2. Its post-block 17 representations are the same path actually read by the action DiT, and video LoRA receives alignment gradients. Both keep native action/video objectives. Teachers, freeze scopes, offline generation and online references differ across systems and cannot be reduced to the causal effect of one scalar loss.

## 3. Data, training and evaluation protocol

Post-training uses 308 qualified train episodes and 71 episode-disjoint validation episodes, with 4861 unique training windows per policy and 5000 action updates. No old validation episode was added to training. S-VAM distillation uses 300 fixed generated training clips covering 271 episodes and 30 validation clips from 10 different episodes. Each decoder initialization receives 8000 updates with batch 1, accumulation 1 and constant-LR AdamW(1e-4). Both semantic and geometric MSEs update in the same optimizer step; the teacher/video backbone is frozen. This is 8000 clip presentations, not 8000 new demonstrations.

The S-VAM paper reports 50k distillation steps on a single H100, whereas its released README examples specify semantic 10 epochs and geometry 5 epochs at batch 2; the training parsers default to 20 epochs. These are recorded separately. Original generated-corpus size and directly comparable batch/exposure information are not established, so a step-count ratio is not a training-volume comparison. The original action expert/aggregation and compute budget also differ from our retained DiT4DiT action adapters.

Historical configurations/checkpoints were selected on validation and locked before final outcomes. Plus micro averages all 89 variants; macro equally weights 30 task/category cells, including one lighting cell with two rather than three variants. The three seeds share tasks/variants and are not three independent new task sets. Prespecified paired intervals resample 10 task clusters retaining seed/case structure and condition on these chosen seeds/variants. A later task sign-flip/Holm analysis is explicitly supplemental.

## 4. Historical formal results

|configuration|training seeds|new clean %|old paired-clean %|Plus micro %|Plus macro %|
|---|---:|---:|---:|---:|---:|
|continued_baseline|3|98.0|96.7|49.8|50.4|
|frozen_video_baseline|3|94.7|96.7|52.1|52.6|
|svam_cosmos|3|99.3|100.0|51.3|51.9|
|svam_structure_control|3|98.7|93.3|49.4|50.0|
|robustwam_cosmos|3|98.0|93.3|49.1|49.6|
|agra_cosmos|3|100.0|96.7|53.9|54.4|
|robustwam_query_control|3|98.0|96.7|51.3|51.9|

|method|prespecified control|macro difference pp|conditional95% interval pp|
|---|---|---:|---|
|svam_cosmos|svam_structure_control|+1.85|[-1.48,+5.19]|
|svam_cosmos|frozen_video_baseline|-0.74|[-3.33,+1.48]|
|robustwam_cosmos|robustwam_query_control|-2.22|[-6.67,+2.59]|
|robustwam_cosmos|continued_baseline|-0.74|[-4.44,+3.70]|
|agra_cosmos|continued_baseline|+4.07|[+1.11,+7.41]|
|agra_cosmos|frozen_video_baseline|+1.85|[-0.37,+4.07]|

|configuration|lighting micro success %|background micro success %|sensor-noise micro success %|
|---|---:|---:|---:|
|continued_baseline|75.9|17.8|56.7|
|frozen_video_baseline|77.0|20.0|60.0|
|svam_cosmos|80.5|17.8|56.7|
|svam_structure_control|73.6|18.9|56.7|
|robustwam_cosmos|77.0|20.0|51.1|
|agra_cosmos|81.6|20.0|61.1|
|robustwam_query_control|77.0|15.6|62.2|

AGRA versus continued improves in all three training seeds, but the post-outcome task sign-flip p=.0625 and six-comparison Holm p=.375 do not establish broad adjusted significance. Its declared comparison against frozen video also crosses zero. S-VAM versus its structure control and Robust versus its query control have intervals crossing zero. These are limited statements about this fixed visual subset and training budget, not proof of general superiority or universal harm. Per-seed counts and original statistical details remain in the unchanged v3 artifacts.

## 5. Mechanism diagnostics and training sufficiency

The v4 analysis reviewed 26 preselected existing-video cases using agent-assisted contact sheets, with zero human confirmations. AGRA wins and losses commonly diverged during transport/placement rather than clearly at initial target recognition. Among 30 background variants, 22 failed for all 21 trained policies. Fixed review samples included approach/closure stalls and observable distractor manipulation; texture also changed object contrast. The evidence does not identify a universal background-attention shortcut.

Thirty old-development clean/perturbed input pairs were verified to have identical full physical state, proprioception, instruction and camera geometry. AGRA slightly increased current action-path feature invariance but did not reduce background-induced action changes. Its future projector readout did not beat repeat-current teacher features. Neither result identifies the causal contribution of current versus future alignment targets. We therefore did not remove future supervision.

S-VAM had already learned its generated targets. V5 recovered all saved learning points rather than treating a final loss as convergence evidence. All optimizer parameter step counters at the 8000 checkpoints equal 8000. Constant LR and repeated exposure to a fixed corpus are explicit. The heldout semantic future MSE at seed 0 is .24148 versus .34576 for repeat-current; geometry is .43979 versus .70103. The exact repeat-current future cosine references, computed on CPU from existing targets, are .77956 and .86052. Per-camera/current-time prediction curves were not logged and remain unavailable.

From 6000 to 8000 updates, heldout semantic MSE falls 5.18%–9.12% across the three seeds; geometry falls 5.25%–6.80%. Improvements cover 9–10 of the 10 validation episodes in each branch/seed comparison. This supports continued validation progress on the fixed generated-target distribution. It does **not** establish a plateau, broader future generalization or a control improvement. Historical AGRA/Robust action, video and alignment training losses and their 142-window/71-episode validation points are likewise retained; unavailable validation-video/per-view curves are not invented.

![S-VAM validation progress](figures/svam_learning_raw.png)

The v4 S-VAM future-only interventions changed actions weakly, with raw-video context contributions larger than predicted semantic/geometry contributions. V5 locates this measurement before nonlinear fusion and verifies that the output projection grows away from zero. Fusion adds an FP32 residual to FP32-converted native features, then casts the memory to BF16 for the original action DiT. Actual cast changes are recorded for every native first chunk. Some elementwise changes disappear, others remain; neither small input RMS nor FP32 sensitivity alone establishes quantization as the failure cause. We do not amplify residuals, change precision or add normalization.

Robust matched-noise-time diagnostics show almost identical auxiliary-head predictions for training-style noisy-GT actions and actual sampled trajectories. Thus an execution-input distribution gap is not supported as the principal explanation in those controlled conditions. Raw queries vary over time; their cross-time cosine is much lower than the head output, so all-query collapse is unsupported. Fixed episode-disjoint probes did not reveal incremental useful query readout, but a negative small probe cannot exclude other information. Different sampled actions may imply different correct futures.

## 6. New S-VAM closed-loop intervention

We fixed 20 old-development cases before viewing new outcomes: one clean init0 and one exposed OOD variant per task, with the old evaluator category rotation. The two locked seed0 / 5000-step S-VAM policies each run native, repeat_predicted_current and reverse_future_time, totaling 120 new valid rollouts. Both interventions modify semantic and geometry predictions only at T1–4, separately within views, while retaining predicted T0, current references and raw video memory. Per-time/per-view RMS matching is identical to the prior diagnostic. No future observation, state or action is accessed.

Counter, reference cache and RNG are reset for every trial. Initial full state and first RGB/proprio/instruction are exactly matched across all conditions and models, with video/action chunk seeds 7+i / 8+i. Once policies act, states can naturally diverge. First-eight-command differences refer to a shared generating observation/noise; longer prefix action differences are explicitly state-confounded. Valid 520-step failures are not rerun.

|policy|scope|native successes|repeat current|reverse future|
|---|---|---:|---:|---:|
|svam_cosmos|clean|10/10|10/10|10/10|
|svam_cosmos|plus|5/10|6/10|7/10|
|svam_cosmos|all|15/20|16/20|17/20|
|svam_structure_control|clean|10/10|10/10|10/10|
|svam_structure_control|plus|6/10|5/10|6/10|
|svam_structure_control|all|16/20|15/20|16/20|

All paired changes are retained rather than showing intervention-induced failures alone:

|policy|intervention|native success→intervention fail|native fail→intervention success|net intervention−native|
|---|---|---:|---:|---:|
|svam_cosmos|repeat_predicted_current|0|1|+1|
|svam_cosmos|reverse_future_time|0|2|+2|
|svam_structure_control|repeat_predicted_current|1|0|-1|
|svam_structure_control|reverse_future_time|1|1|+0|

|intervention|S-VAM net success change|structure-control net change|cases with different responses|
|---|---:|---:|---|
|repeat_predicted_current|+1|-1|task04_plus, task06_plus|
|reverse_future_time|+2|+0|task04_plus, task09_plus|

S-VAM gains task06_plus under both replacements and task09_plus under reversal; it loses no native success. The control loses task04_plus under both replacements and gains task06_plus under reversal only. These different paired responses do not support a net control advantage for the learned future outputs in this limited test. They also do not justify selecting a replacement policy on these exposed cases or removing all future information: raw future video tokens and the predicted-current path remain.

Actual executed-command differences from the shared initial observation/noise are reported below. Units are control-command units, not measured Cartesian displacements or angles.

|policy|intervention|mean first-8 translation-command RMS change|mean first-8 rotation-command RMS change|gripper disagreements / 160|
|---|---|---:|---:|---:|
|svam_cosmos|repeat_predicted_current|0.0008767|0.0003217|0|
|svam_cosmos|reverse_future_time|0.0008234|0.0002542|0|
|svam_structure_control|repeat_predicted_current|0.0008995|0.0003410|0|
|svam_structure_control|reverse_future_time|0.0005123|0.0001683|0|

![All new paired development outcomes](figures/closedloop_all_cases.png)

These outcomes estimate dependence under specific inference interventions in a single trained seed and 20 exposed cases. Equal totals can hide opposite per-case changes. A drop under replacement can also reflect out-of-distribution fusion inputs; the same-structure control helps interpret this but does not fully eliminate it. No effect in this small test would mean no observed net benefit here, not that future representations are completely useless. All 120 videos, commands and paired cases are available for inspection; none is human-annotated.

An additional CPU module check, recorded before reading the new success outcomes, limits interpretation of simultaneous time reversal. Before RMS matching, reversing both predicted branches permutes entire context rows because the raw future video group repeats and fusion adds no new temporal slot code. Attention is permutation invariant up to rounding; embedded time identity moves with each vector. Per-slot RMS matching additionally changes amplitudes. Thus this condition does not isolate dependence on temporal order. The protocol is retained unchanged, and this property does not establish a broken decoder or absence of future information.

## 7. Resource accounting, limitations and next decision

The three decoder runs cost 0.4019 allocated GPU-hours separately from 0.4050 hours for 330-target production/teacher extraction. Seed0 used three active allocations totaling 471 seconds; seeds1/2 each used 488 seconds. Training-loop-only and teacher-only wall times were not separately logged. The retained 330-target cost includes the first 30-case native diagnostic and the remaining 300-case production; an earlier 308-second archived sampler-precision attempt is listed separately(.0856 GPU-hours). These are components of, not additions to, the historical v3 total 74.48 allocated GPU-hours. V4 used .4003 GPU-hours. V5 currently records 1.3039 GPU-hours in its Slurm ledger, including model loads and simulator work, under a 5-hour cap; no new training or GPU checkpoint-curve supplementation was run. Neural chunk latency differs from end-to-end simulation latency and includes current online DINOv2/DA3 references for S-VAM.

Historical resource measurements, recovered without rerunning policies: training columns below are the recorded seed0 update-only measurements, excluding setup, host decoding and validation. Inference ranges span the three formal seed policies and describe each last execution segment, excluding rendering/IPC/initialization. Allocated wall costs are accounted separately above.

|policy|seed0 update-only hours|seed0 train peak allocated GiB|inference median seconds / 8 actions, seed range|inference peak allocated GiB, seed range|online visual teacher|
|---|---:|---:|---|---|---|
|continued_baseline|1.1881|5.91|0.244–0.250|20.47–20.47|none|
|frozen_video_baseline|0.2480|5.87|0.216–0.218|20.46–20.46|none|
|svam_cosmos|0.3159|23.04|0.285–0.300|22.98–22.98|DINOv2 + DA3 current references (included)|
|svam_structure_control|0.3943|23.04|0.290–0.300|22.98–22.98|DINOv2 + DA3 current references (included)|
|robustwam_cosmos|1.3137|20.72|0.247–0.255|20.48–20.48|none|
|agra_cosmos|1.2777|20.87|0.243–0.245|20.48–20.48|none|
|robustwam_query_control|1.2251|20.54|0.245–0.249|20.48–20.48|none|

Major limitations are fixed known tasks, limited visual variants, only three training seeds for the historical comparison, one seed for the intervention, small generated-target validation, and constrained action-adapter capacity. Architecture/freeze/teacher/online-cost differences prevent a single-loss causal claim. Historical final is exposed for later development. We have not established optimal training length, full-head adaptation sufficiency, a universal background mechanism or global absence of useful query information.

The single justified next experiment is a **planned, not run** seed0 decoder continuation from 8000 to at most 12000 updates, keeping data, teachers, architecture, optimizer and sampling fixed. Expected cost is .10–.20 H100 GPU-hours with a .25-hour cap. Its purpose is training sufficiency, not a promised OOD win. If later control performance of a new decoder is assessed, its fusion/action adapters require a separately matched training protocol; plugging a new representation into the old head is not an equivalent trained-policy comparison. No 50k run, action continuation, broad hyperparameter search or new three-seed cohort was started.

Data-preservation note: an auxiliary collector restart flag overwrote the first smoke raw tensor with the first pending native capture. A late archive is a duplicate of task01_clean. All per-case fusion statistics and all rollout outcomes/actions/states/videos remain intact, as do v3/v4 artifacts. CPU arithmetic verification deduplicates retained payloads by hash; duplicate archives are not independent samples, and additional captures after infrastructure resume have their actual source cases recorded. The actual-constructor minimal reproduction and future fix are preserved; the locked policy code and valid trials are not changed or repeated.

## 8. Course conclusion

This project demonstrates a reproducible gap between learning predictive visual targets and establishing robust control gains in a resource-bounded Cosmos policy adaptation. AGRA has a limited historical positive signal; S-VAM target prediction is learned and still improving, while additional control benefit remains a narrower empirical question answered here only by the fixed development intervention. Robust auxiliary-readout weakness is real, but complete raw-query collapse and a dominant train/execution input-gap explanation are not supported. The evidence supports cautious, system-specific conclusions and a bounded sufficiency experiment, rather than a claim that visual foresight universally succeeds or fails.

## Evidence and references

Primary method sources are the locally saved S-VAM paper(arXiv:2603.16195v1) and official commit 70e89a0f5e2c2b578039d3aba21609effeb706b7, Robust-WAM paper(arXiv:2608.05903v1) and release commit df1fe8b492705d72b30ab6337b0101ca1023aa92, and saved AGRA paper(arXiv:2606.12217v1). An official AGRA implementation was not established in the earlier audit. The teacher/video/action changes and unverified details are documented in [method_fidelity.md](method_fidelity.md).

Original formal tables and protocol remain at the project root (`formal_*_v3`); v4 mechanisms remain under `alignment/v4`. This report links the v5 [measured learning progress](learning_progress.md),[all new trial results](svam_closedloop_ablation.csv),[paired changes](closedloop_paired_changes.csv),[allactual videos](review_gallery/index.html) and[conditional next-step plan](conditional_next_step.md). Source/checkpoint/plan hashes, Slurm logs and reset/RNG traces accompany the executed results.
