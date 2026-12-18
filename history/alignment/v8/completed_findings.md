# V8 completed paired development experiment

2026-11-07. Both models completed2000 independent common-C0 optimizer updates and
80/80 valid new development rollouts. Evaluation6858300 completed exit0:0 in3650
allocated H100 GPU-seconds; CPU paired summary6858301 and video sheets6858573
also completed. This report freezes the2000-step outcome before any continuation.

## Actual control outcomes

|Model|Clean|Lighting|Background|Sensor noise|OOD total|
|---|---:|---:|---:|---:|---:|
|Prior v7 no-augmentation reference, reused|10/10|8/10|4/10|3/10|15/30|
|Augmentation-only matched control|9/10|8/10|5/10|4/10|17/30|
|Augmentation + memory consistency|9/10|9/10|6/10|4/10|19/30|

The added consistency loss yields2/30 extra OOD successes (+6.67 percentage
points), consisting of3 gains and1 loss. All10 clean success labels remain
identical, including the mug/microwave failure. The comparison with the prior v7
reference also changes augmentation/objective/compute and cannot isolate alignment.
Its40 trials are reused:120 reference-table rows are NOT120 new rollouts.

|Case|Benchmark task|Official variant|Change versus augmentation-only|
|---|---|---|---|
|plus_case010|3, black bowl into drawer and close|table_22|failure→success|
|plus_case013|4, white/yellow mugs onto two plates|table_27|failure→success|
|plus_case018|6, white mug/plate and pudding to its right|light_18|failure→success|
|plus_case025|8, both moka pots onto stove|table_2|success→failure|

All40 matched-v8 starting physics/input pairs are exact. All80 comparisons with
the reused reference also pass. Counter, cache and per-chunk RNG traces pass.
Trajectories may diverge after execution.520-step failures remain failures, not
infrastructure exclusions or rerun candidates. All80 planned cases are valid.

This is one seed and one exposed development case per task/category, not full
LIBERO-Plus or an independent final test. The modest mixed signal is not a
general or statistically established robustness gain. OOD19/30=63.3% remains
26.7 points below clean90%; sensor4/10 remains50 points below clean. The goal of
substantially improving OOD toward preserved clean performance is NOT achieved.
The reserved140-case protocol remains unused; v3 final is not rerun or reclassified.

![Completed success rates](figures/completed_success_rate.png)

## What was aligned

Both arms keep the same released C0 native action base, action/video rank8 LoRA,
and zero-initialized eight-depth residual readout. The native four-step sampler,
action normalization, horizon/replanning and current-plus-future-noise interface
are unchanged. The loss compares actual post-bridge action-read memories between
clean and augmented current observations, with the clean student target detached
and future initial noise identical. It uses no DINO/Theia/ground-truth future
teacher. The two arms share augmentation, action/video losses, initialization,
sampling order, LR and update budget; effective auxiliary coefficients are0/.1.
The raw common CLI weight.1 in both old protocols is preserved and does not
represent the control's effective objective; every executed update verifies this.

Both arms visit308 training episodes and1987 unique windows in2000 presentations,
including924/924 episode-thirds.151 episodes have a last10% sample. No whole-third
omission was found. Dataset and benchmark task-number conventions differ, but
all10 instructions match exactly; task_index_mapping.csv provides the explicit
mapping without rewriting raw records. C0 sawlibero_all; post-training isLIBERO10.

## Learning evidence and limitations

Final20-window/10-episode validation, control versus consistency:

|Metric|Control|Consistency|Relative difference|
|---|---:|---:|---:|
|Clean actionFM|0.003225568|0.003292317|+2.07%|
|Augmented actionFM|0.029134449|0.029145563|+0.038%|
|Within-model memory relativeMSE|0.112673426|0.095150016|-15.55%|

Memory discrepancy improves in10/10 task episodes, cleanFM in1/10 and augmented
FM in6/10 relative to the matched control. Each model supplies its own changing
clean target: this is not fixed-teacher semantic accuracy. From1000 to2000 both
arms' clean/augmented FM and memory discrepancy still improve, while cleanFM
remains worse than C0 initialization. Neither plateau nor sufficient control
training is established. Validation uses only10 of71 eligible episodes at25%/75%
trajectory times; it does not measure terminal-phase mastery. Extra loss fitting
does not establish control benefit; the actual paired outcomes above are separate.

![Frozen final validation curves](figures/validation_loss_both2000.png)

## Recorded-video inspection

Prelocked rules generate10 contact sheets/30 existing clips: all four flips plus
deterministic common-success/failure examples in every OOD category. CPU cost42s;
zero additional rollout/GPU work. An AI inspected the four flip contact sheets
at0/100/200/300/400/500; no human review is claimed. Blank cells follow termination.

- Case010: the two failures remain near the opened cabinet/drawer in sampled late
  frames; consistency finishes at284. Sparse frames do not establish exact contact
  sequence, attention changes, or the cause of success.
- Case013: failures continue manipulating mugs at late sampled frames, whereas
  consistency finishes at263. This is an outcome/trajectory difference, not proof
  that a particular semantic channel caused it.
- Case018: both failures remain near the pudding packaging through late frames;
  consistency changes its visible position/orientation and finishes at426.
- Case025, retained negative example: all move one moka pot onto the stove early;
  consistency then remains near the other pot through late frames and fails520,
  while both other policies succeed. No exact grasp/contact failure is annotated.

Gallery:control_video_gallery.md. All source-video hashes are retained in
evidence/control_video_contacts.json. No new failure-replay simulation was run.

## Costs and next decision

Actual v8 allocation:589s paired smoke+70s gradient diagnosis+7227s training+
3650s evaluation=11536 GPU-seconds,3.2044 H100-hours, below the existing5h stage
cap. CPU jobs are separate. Parent-policy Torch peak allocation during evaluation
is22000140800 bytes for both; this includes parent setup, excludes renderer/driver
memory, and is not full-device NVML peak. Observed resident chunk median latency
is0.2606s control and0.4499s consistency, excluding renderer/IPC/loading. Both use
the same inference code and no online teacher; the sequential-run timing
difference has no established cause and is not attributed to the auxiliary loss.

**Select one bounded matched training-adequacy continuation**, preserving the
current recipe, rather than changing teacher, head, layer, LR or loss together.
The reasons are the finite3-gain/1-loss control signal and still-improving
validation, not a claim of proven robustness. Each arm resumes its own original
locked2000-step optimizer/RNG/data state. First test2000→2016 in separate outputs;
if exact restoration, validation instrumentation and native inference pass,
resume the ORIGINAL2000 snapshot to total5000 (3000 new updates each). Smoke
weights are discarded. Preserve checkpoints/actual validation at2500/3000/4000/
5000 plus inherited2000.5000 is a fixed diagnostic point, not a selected formal
test checkpoint. Old2000 results/checkpoints remain unchanged.

Measured paired training estimate11396s=3.166 GPUh. This additional cohort has
its own transparent incremental ceiling:600s resume smoke+11700s training+5400s
conditional80-case development evaluation=17700s=4.9167 GPUh. It is additional to
the3.2044h above; the old stage's budget record is not retroactively increased.
Only the smoke may be submitted after the decision/source/case/budget plan is
locked; full training requires actual smoke evidence. No Theia/S-VAM expansion,
50k distillation,10k/20k action training, new teacher or heldout evaluation is
selected. Formal multiseed work still requires a locked candidate and independent
validation. Negative continuation results will be retained without score-driven
failure reruns. The overall project goal remains active and unproven.

Evidence:closedloop_by_case.csv,closedloop_paired_cases.csv,reference_success_summary.csv,
evidence/closedloop_summary.json,evidence/reference_comparison.json,
evidence/matched_validation_complete.json,evidence/conditional_continuation_cost.json.
