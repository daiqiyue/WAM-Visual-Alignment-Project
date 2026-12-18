# Why clean control collapsed with the learned32 interface

This consolidates completed evidence. It does not add training to the failed32 branch or repeat the large evaluations. Historical checkpoints, results and protocols remain unchanged.

## Direct answer

The strongest evidence points to replacement of the action expert's visual input, together with limited adaptation of that expert. The failed branch did **not** train a complete action head from scratch as requested. It froze approximately163.07M action-body parameters and trained475,136 Q/V LoRA parameters, alongside the predictive reader, projection and video LoRA. This is an implementation gap, rather than evidence that a fully retrained head cannot use predictive states.

The decisive comparison uses exactly the same none20k checkpoint, SHA908b2c731b1b68abd603928c18a9304c05d3736213ab5580c557f7b47ae89184:

| Action expert visual input | Clean success | Action flow-matching validation loss, same20 windows |
|---|---:|---:|
| Learned32, replacing original visual memory | 5/20 (25%) | 0.057978 |
| OriginalH17 memory,784tokens, zero optimizer updates | 20/20 (100%) | 0.003233 |

Fifteen paired cases changed from failure to success, none from success to failure. Initial physics/RGB/proprio and RNG rules were paired; trajectories naturally diverge after different actions. Precision, policy weights, action normalization, action positions,4sampling steps and8actions per replan were held fixed. This is evidence for interface recovery, not an alignment benefit. These20 exposed development cases and one training seed do not establish general100% clean success.

## What was actually changed by32tokens

The successful native route supplies H17 memory with2latent time positions ×2cameras ×14×14locations=784tokens, plus the original multi-layer residual readers. The failed route takes current slots atH8/H17/H27, predicts2future horizon groups ×2views ×8queries=32states, projects512→2048 and completely replaces that memory. There is no original-memory bypass in that failed route.

The change therefore includes temporal routing, spatial compression, channel coordinates, scale and the trainable adaptation range. It is not a controlled test of token count alone. The video forward already contains future-noise positions; reading current-layer slots does not mean the video has no future tokens.

Measured pre-K/V RMS was approximately127.91 for native memory versus2.48 for learned32. Later read-only observations covered all8action readers ×4sampling steps ×20validation windows ×3routes=1920records. Learned32 normalized attention entropy averaged0.995111 versus0.564566 native and0.692562 spatially pooled32. This suggests weak selectivity on the new input, but does not prove the actor ignores the image: even a mean value may depend on observation. Pooled32 remained selective yet its actionFM was also poor(0.058964), so scale adjustment or sharper attention alone is not a demonstrated fix. Per-layer exceptions were retained in the original report.

## Training and inference checks

Completed checks verified actual20k optimizer counts, changes in intended trainable tensors, strict checkpoint restoration,40first-action-chunk exact replays, loss-only teacher removal, action normalization/positions,4step sampling,8action replanning and counter/cache/RNG resets. A limited complete-video train/eval comparison coveredC0 andnone20k on4windows and2noise rules and found exact agreement. Read-only attention instrumentation preserved60paired outputs/RNG states and all model-state fingerprints.

These bounded checks do not support a deployment-protocol mismatch as the main explanation; they do not prove all code is bug-free. Renderer/input-guard failures before any policy action were separated from valid520step policy failures. Strict guards were not relaxed.

Subsequent full-head512step tests genuinely updated163,548,680 action parameters and passed optimizer/RNG restoration. The preselected fixed-input reference head scored0/20 clean, all valid step limits. This used20training episodes and512updates; it does not establish convergence or justify automatic additional steps. The other two diagnostic heads have no closed-loop score in that experiment.

## Comparison with completed reliable-interface policies

These are separate5000update models, not the same-weight intervention above. All preserve784tokens and the main action architecture, train on308cleanLIBERO10 episodes, keep71validation episodes separate and cover4877distinct training windows. C0 was released after exposure tolibero_all.

| Native-interface5000 cohort | Clean | VisualOOD development subset |
|---|---:|---:|
| No visual alignment, continued-training baseline | 20/20 (100%) | 65/120 (54.2%) |
| V-JEPA2 current relation target | 19/20 (95%) | 68/120 (56.7%) |
| V-JEPA2 near-future relation target | 20/20 (100%) | 67/120 (55.8%) |

The420unique rollouts are already completed and independentlyCPUverified. OOD includes lighting, background texture and image noise,40cases each, restricted to the exposedLIBERO10/Long development subset. It is not fullLIBERO-Plus or an unseen final test. Small paired OOD differences have intervals spanning zero and do not establish general robustness gains.

## Decision and current execution boundary

Do not continue the failed32 checkpoint simply by increasing steps. Keep native memory as the reliable reference; a future scratch-head/interface redesign must be an independent experiment and first demonstrate clean compatibility. Do not attribute the clean recovery to alignment.

The later explicit goal-resumption event is separately recorded in[USER_RESUME.json](../v107_action_key_main/USER_RESUME.json). The authorized v107 experiment retains native784 and compares three independentC0 action-key supervision settings at the previously locked20000total budget. It is not failed32 continuation. Its new clean/OOD results remain unavailable until training and evaluation actually complete.

An independent execution diagnostic bug was found before the15000update milestone: a fixed window lacks a complete near-future target, correctly giving zero auxiliary loss, while the old debug assertion wrongly requires a nonzero auxiliary gradient. CPU7178352 reproduced the original failure and exact optimizer/RNG equivalence of a mask-aware diagnostic exemption(4tests); CPU7178524 passed3execution/provenance tests. Core losses, masks, optimizer, data and budget remain byte-identical. This is unrelated to the earlier32clean collapse.

Only affected current/future main jobs were stopped before their first milestone; their4872logged discarded main updates and8317allocatedH100seconds are preserved, including possible unlogged in-flight-update uncertainty. Healthy none7177286 was not restarted. Replacements7178525/7178526 use separately hashed diagnostic-only execution sources and the same own16qualification prefixes; they must repeat actualC0/cold restore checks. Their retained trajectories and aborted computation are reported separately. No old result was overwritten.

## Evidence

- [Actual interface audit](../v68_interface_audit/findings.md)
- [Same-checkpoint clean restoration and paired cases](../v69_native_regression/findings.md)
- [Full-head512step control](../v87_input_recovery/clean_diagnosis_conclusion.md)
- [All-reader attention/value observations](../v108_attention_diagnosis/interpretation.md)
- [Completed native5000 clean/OOD cohort](../v100_native_relation_evaluation/completion_review/decision.md)
- [Masked-target CPU reproducer](../v107_action_key_main/runtime_recovery/masked_diagnostic_review/CPU_result.json)
- [Original interrupted-job disposition](../v107_action_key_main/runtime_recovery/masked_diagnostic_review/original_disposition.json)
- [Current execution status](../v107_action_key_main/STATUS.md)
