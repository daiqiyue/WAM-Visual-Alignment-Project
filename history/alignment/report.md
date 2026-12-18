# Cosmos visual alignment: executed evidence

Updated: 2026-10-26T16:23:25.633639-04:00

18/18 planned method/seed pilots have completed1000 action updates. All completed runs retain restorable delta checkpoints; failed and pending runs remain distinct. This is a bounded post-training study, not a full-benchmark reproduction.

C0 is the published DiT4DiT LIBERO model, whose prior training used libero_all. New training uses only LIBERO-10:20 episodes,60 fixed windows across all10 tasks; validation uses ten different episodes and one fixed window/task. It is held out for this post-training, not claimed unseen by C0. No formal OOD observation, teacher target or success is used for training or model selection.

Each method and training seed independently starts from C0. The original action DiT, normalization, two cameras, horizon8, replan8, dummy wait10 and max520 steps are retained. V2 updates rank8 Q/V action LoRA at1e-5; continued/Robust/AGRA also update video LoRA. S-VAM and its controls freeze video. The original native release is a separate reference because the common current-only interface has a small measured numerical difference.


## Frozen formal subsets

Protocol: `formal_protocol.json`; immutable validation-only choices: `checkpoint_selection.json`. Clean uses inits0/1 per task (20 episodes). OOD gaps use only matched clean-init0. Plus uses the predeclared disjoint30 Long variants. Pending and incomplete outcomes are not scores.

| Method | Seeds completed | Selected checkpoint | Clean | Plus | Light | Background | Noise |
|---|---:|---|---:|---:|---:|---:|---:|
| continued_baseline | 3/3 | v2_pilot1000 | 58/60 | 50/90 | 26/30 | 11/30 | 13/30 |
| frozen_video_baseline | 3/3 | v2_pilot1000 | 58/60 | 47/90 | 26/30 | 10/30 | 11/30 |
| svam_cosmos | 3/3 | v2_optimization100 | 56/60 | 49/90 | 26/30 | 10/30 | 13/30 |
| svam_structure_control | 3/3 | v2_optimization100 | 57/60 | 49/90 | 25/30 | 12/30 | 12/30 |
| robustwam_cosmos | 3/3 | v2_pilot1000 | 58/60 | 45/90 | 27/30 | 7/30 | 11/30 |
| agra_cosmos | 3/3 | v2_optimization100 | 56/60 | 42/90 | 23/30 | 8/30 | 11/30 |
| released | 1/1 | C0 | 20/20 | 17/30 | 9/10 | 4/10 | 4/10 |
| C0_lora_interface | 1/1 | C0 | 19/20 | 17/30 | 9/10 | 4/10 | 4/10 |

Training-seed mean ± sample SD (percentage points, n=3; not a confidence interval):

| Method | Clean % | Plus % | Matched clean0 minus Plus, pp |
|---|---:|---:|---:|
| continued_baseline | 96.7 ± 2.9 | 55.6 ± 1.9 | 37.8 |
| frozen_video_baseline | 96.7 ± 2.9 | 52.2 ± 1.9 | 41.1 |
| svam_cosmos | 93.3 ± 2.9 | 54.4 ± 5.1 | 35.6 |
| svam_structure_control | 95.0 ± 0.0 | 54.4 ± 1.9 | 35.6 |
| robustwam_cosmos | 96.7 ± 2.9 | 50.0 ± 3.3 | 43.3 |
| agra_cosmos | 93.3 ± 2.9 | 46.7 ± 3.3 | 43.3 |

Seed/category details are in `formal_seed_statistics.csv`. Paired task-cluster bootstrap differences are in `formal_uncertainty.json`, conditional on these seeds and selected variants. These do not measure repeated-rollout variance.

Per-case outcomes and automatic termination reasons are in `formal_by_case.csv`. Human semantic failure labels remain pending until reviewed; simulator timeouts count as failures. Inference latency reports distinguish warm clean prompt caches from Plus timings that include first instruction encodings.

## What these results support

The bounded comparison does not establish an OOD robustness improvement. S-VAM has the same pooled Plus score as its no-distillation structure control; AGRA scores below continued training. A smaller clean-to-OOD gap is not an improvement when clean success also falls. These observations concern this small training budget, selected checkpoints and fixed variants, not the original methods in general.

| Comparison | Plus difference, pp | Task-cluster bootstrap 95% interval, pp |
|---|---:|---:|
| svam_cosmos vs frozen_video_baseline | +2.2 | [-2.2, +6.7] |
| svam_cosmos vs svam_structure_control | +0.0 | [-5.6, +4.4] |
| robustwam_cosmos vs continued_baseline | -5.6 | [-14.4, +3.3] |
| agra_cosmos vs continued_baseline | -8.9 | [-17.8, -2.2] |

Intervals resample ten task clusters, conditional on these three training seeds and fixed variants. They do not cover new variants, repeated simulator randomness, or hyperparameter selection. The formal variants are now exposed evaluation data; further tuning requires a new untouched evaluation split.

## Mechanisms and measured costs

| Method | Trainable parameters | Median pilot update, s | Action-update allocator peak, GB | Full formal-job sampled GPU peak, GiB | Current teachers online |
|---|---:|---:|---:|---:|---|
| continued_baseline | 3915776 | 0.833 | 22.05 | 44.61 | none |
| frozen_video_baseline | 475136 | 0.320 | 22.01 | 44.58 | none |
| svam_cosmos | 4366080 | 0.189 | 8.59 | 49.69 | DINOv2 + DA3 |
| svam_structure_control | 4366080 | 0.188 | 8.59 | 49.58 | DINOv2 + DA3 |
| robustwam_cosmos | 5888768 | 0.817 | 22.26 | 44.72 | none |
| agra_cosmos | 5493504 | 0.811 | 22.44 | 44.72 | none |

Update medians include data/preparation time where recorded and use bounded training caches. These are action-update allocator peaks, not whole-job/system GPU peaks. Baselines may include cold instruction encoding during updates, while S-VAM warms all prompts in prior regression/distillation; do not infer a full-system memory advantage from those unequal phase peaks. Native CUDA/EGL allocations are outside PyTorch allocator statistics. Inference timings and model setup are recorded separately per method/seed in formal_results.csv: clean has prompts warmed by offline validation; Plus includes first prompt encodings. S-VAM rollout timings include both current-reference encoders. Native release timings include its unmodified encoding path. Frozen-baseline updates also compute a constant frozen-video diagnostic forward; S-VAM omits that constant loss and its64-entry current-reference cache covers the60 training windows. These are system costs, not isolated loss costs.

S-VAM uses DINOv2 semantic patches and DA3 ViT-G/14 block19 stage0 geometry hidden features from40 actual C0-generated trajectories. First-pass features and full20-step samples share initial noise, scheduler and hashes. Thirty cases train independently seeded100-step decouplers; ten other training episodes provide internal regression holdout. The generated-target cache is943,986,312 bytes; no dense multilayer Cosmos cache is stored. Current reference features remain online. No-distill structure control retains the same modules and reference encoders.

Robust-WAM uses eight future-time/view queries inside the native action DiT, preserving original action positions. Frozen real-future DINOv3 CLS is loss-only; inference retains queries and removes teacher/head. AGRA aligns post-block8 features from the same current-only forward whose post-block17 features feed actions, to real RGB offsets[0,2] DINOv2 patches (448 input, per-view32→14 grid). Video LoRA receives alignment gradients and influences actual actions; teacher/projector are removed at inference. All three are declared Cosmos adaptations, with different teachers, modules, update ranges and offline costs. No system difference is attributed solely to one loss.

Slurm allocated GPU-hours, including setup, failures/retries and currently elapsed running jobs: **19.953** (snapshot 2026-10-26T20:22:24.131771+00:00). Pending jobs cost zero and are not completed training.

| Recorded allocation category | GPU-hours |
|---|---:|
| training including failed attempts | 4.799 |
| self-generated targets / teacher extraction | 0.090 |
| simulation evaluation | 14.694 |
| future-preview diagnostics | 0.064 |
| recovery / audits | 0.306 |

Shared first-seed optimization jobs cannot be assigned exactly to each arm from Slurm totals; their actual job cost is retained rather than inventing a per-method split. Per-run logs contain update time, memory, changed-parameter count and checkpoint bytes. Extra S-VAM generation/distillation is separate from the common1000 action-update budget. The account shares a1920 GPU-running-minute limit with unrelated jobs, which were not changed. Storage measurements/budgets and exact limits are in RUN_PLAN.yaml; unique existing weights and failed results were preserved.

| Method | Clean chunk median, ms | Plus chunk median, ms | Direct training GPUh, all seeds | Formal GPUh, all attempts |
|---|---:|---:|---:|---:|
| continued_baseline | 225.1 | 222.6 | 0.941 | 1.525 |
| frozen_video_baseline | 196.9 | 198.1 | 0.444 | 2.051 |
| svam_cosmos | 260.6 | 259.6 | 0.395 | 2.146 |
| svam_structure_control | 259.0 | 261.8 | 0.391 | 1.474 |
| robustwam_cosmos | 230.0 | 227.9 | 0.965 | 2.566 |
| agra_cosmos | 223.9 | 224.7 | 0.963 | 1.813 |

Latency is the median of three per-seed medians for one eight-action chunk, not one simulator step. It is a recorded neural-path timer: S-VAM includes current encoders; isolated Robust timing excludes IPC. Setup, corruption rendering and failed/invalid attempts are included in Slurm allocations, not that neural timer. Hardware/node and prompt-cache differences remain. Direct training attribution excludes shared legacy seed0 jobs and target generation; global totals above include them.

Robust seed0 compatibility recovery uses a fresh simulator process per remaining trial with the same locked parent policy. The actual IPC8x7 action comparison was bitwise equal; checked initial simulation states exactly matched the native reference. All old valid successes/failures are reused, never rerun. Neural timing excludes IPC, while Slurm cost includes all child setup; trial wall time includes transfer but excludes worker import. One slow trial eventually returned after714.76s and was preserved, so it was not a proven permanent hang. Node/process-layout changes confound the precise cause of the slowdown.

A bug in the first isolated Plus harness failed to reset the parent policy call counter between trials. It was detected after five raw results and cancelled after seven. The entire seven-result Plus phase, successes and failures alike, was marked invalid_protocol and archived; none of its records or videos entered the corrected output. The valid clean20 were retained. Corrected job6617558 resets the parent counter and RNG per trial, asserts every chunk index, and records video seed7+j / action seed8+j. The final delivery audit checks every completed corrected trace. Weights, selected checkpoints, formal cases and locked model/evaluator sources did not change.

Per-seed directly attributed training allocations, all inference attempts, full-job GPU/RSS samples and source job IDs are in resource_usage.csv. Previous-attempt cost can include salvaged valid trials and must not all be called wasted work. Full-job Slurm values are sampled maxima, separate from action-stage PyTorch allocator peaks.

## Findings and limits

The preliminary seed0 optimization100 clean smoke scored continued9/10, frozen10/10, S-VAM9/10, structure control9/10, Robust10/10, AGRA9/10. Each scored3/3 on the first three development variants, all for one basket task. This was not evidence of OOD improvement. Native released clean smoke was10/10; common C0 was9/10. All v1 full-head1e-4 trained arms failed their clean smoke (0/10); their checkpoints/logs remain in results.csv. Moving to v2 changed precision/trainability and learning rate, so that revision is not a loss-only ablation.

Three predeclared genuine future-video comparisons show stable scene layout over a nominal0.4s after no-op removal, with small actual motion. This does not establish long-horizon/contact accuracy. Locked post-training matched-noise samples are in outputs/posttraining_future_review/three_tasks_all_models_slow.mp4; inspected mug/drawer end frames remain visually close to C0, with wrist-view motion mismatch persisting in the drawer example. No obvious dynamic prediction improvement is established. The original video is outputs/future_review/three_tasks_slow_comparison.mp4; GT is displayed only as a review reference. S-VAM branch ablation changes actual seven-dimensional physical actions by0.003662109375 in a matched-noise audit. This verifies wiring, not improved success.

Microwave smoke failures were520-step simulator timeouts with incomplete transport/placement in sampled frames; the frozen no-alignment control also succeeded. These are agent visual observations, not human labels or contact-force diagnoses. Formal failure metadata/recorded failures are available per case; human semantic annotation remains pending. Formal uncertainty is conditional on the selected tasks, variants and three seeds, with one rollout per case/seed; it does not estimate repeated-rollout variance or full benchmark performance.

Infrastructure errors are separate from policy failures: bf16 endpoint assertion before updates; nondeterministic resume repaired with deterministic kernels; DA3 meta initialization repaired without regenerating valid clips; extreme EGL/render slowness and one abort, with recovery at incomplete-trial granularity and valid completed trials reused without rerunning; Plus isolated asset/texture links; shared robosuite temporary-log permission repaired via per-run routing. A batch can restart for a different later trial; driver probes do not prove the precise cause. Five official corruption functions passed synthetic-only compatibility tests. The old baseline gradient selector included action LoRA; a corrected video-only audit actually found144 upstream video tensors with nonzero action-loss gradients, with no optimizer step. Old metrics were preserved with this limitation.

## Artifacts

- Full optimization history: results.csv and runs.jsonl.
- Formal per-seed/category results, latency/memory: formal_results.csv; per-case outcomes: formal_by_case.csv.
- Seed means/SD and task-paired uncertainty: formal_seed_statistics.csv and formal_uncertainty.json.
- Exact sources/adaptations: ../METHOD_MAPPING.md; live state/budget: ../STATUS.md and ../RUN_PLAN.yaml.
- Independent delta checkpoints: outputs/<method>/seed<seed>/<candidate>/latest.pt, verified by checkpoint_selection.json.
- Commands and recovery instructions: README.md.

Delivery audit: 1000/1000 valid final episodes; all-complete=True. Automatic termination counts: {'simulator_success': 698, '520_step_limit': 302}. Selected checkpoint/source/cache hashes and all corrected Robust seed0 Plus action-chunk seeds are checked in evidence/delivery_audit.json. Human semantic labels remain pending; agent observations are in outputs/formal_failure_review/agent_visual_review.json.

Measured project components occupy 102.331 GB, leaving approximately 17.669 GB against the120 GB project budget. The20 GB reserve target is not met. This preserves existing unique weights, failed runs and raw protocol-error evidence; the component snapshot and measurement scope are in evidence/disk_delivery_measurement.json.

Metadata note: a legacy clean-status text label still says one init; frozen protocol, per-trial metadata and report use the actual two inits/task. Numerical outcomes are unchanged.
