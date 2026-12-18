# v24 native sampled-action stage diagnosis

This is a read-only diagnosis after the completed v24 negative development experiment. It is not a new alignment method, a continuation of training, or a new closed-loop evaluation.

Use the exact locked5,000-step background-augmentation, Uniform Memory, and Velocity+Memory endpoints. Reuse the same first validation episode per LIBERO10 task and both cached windows at floor((episode_length-1)*0.25) and0.75:20 windows from10 independent post-training validation episodes. These windows were already used for development validation; they are not a new blind test. All three settings use exactly the same current inputs and noise rules.

Predict from four current-image conditions: clean, existing photometric, existing native-background plus photometric, and the existing official external-optical cache. Current images/proprio/instructions are in current_inputs.npz. Future action labels are in a separate metric_targets.npz and decoded only in CPU scoring after prediction. Integrity hashes may read files, but labels never become actor inputs. Real future RGB is not included in the input cache. Native future Gaussian slots, eight video memories, the action expert, four Euler steps, precision and action protocol remain unchanged.

The observer records the sampler's returned normalized action tensor and returns the exact same object. Actual GPU parity must verify unchanged robot commands and RNG consumption. Every loaded delta tensor and all model parameter version counters must remain unchanged. No optimizer is created.

All3 settings x20 windows x4 domains give240 retained predictions. There is also one observer parity reference call per model, not three extra demonstrations. Video seed900+validation_index and action seed901+validation_index are fixed across conditions. Each window is sampled independently with cleared runtime reference cache and reset RNG rules.

CPU metrics report masked normalized6D/7D error to the recorded demonstration, continuous executed-command error, gripper accuracy and own-clean prediction differences. A demonstration is one feasible behavior, not a unique correct action. These are offline surrogates, not task success or proof of a causal failure mechanism. Early/late windows are teacher-forced states from demonstrations, not a paired whole rollout. Previous FM velocity losses are reused from saved validation records, not compared numerically as the same loss definition.

Entry points: evidence/plan.json, evidence/CPU_submission.json, evidence/CPU_preflight.json, evidence/GPU_submission.json, outputs/status.json and evidence/completed.json. Missing outputs mean not run or not completed. Primary code is in personal scratch; all new logs, inputs, predictions, plots and source archive are under the shared evidence/outputs/jobs links. No old v3/v4/v24 result is overwritten.
