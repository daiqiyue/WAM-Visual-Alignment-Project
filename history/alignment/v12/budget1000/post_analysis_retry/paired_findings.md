# Fixed1000: descriptive paired control comparison

Both checkpoints: seed0,1000 updates. All60 trials and30 paired starts audited. GPU job TIMEOUT after all results were committed; not a successfully terminated job. Exposed development subset, not full LIBERO-Plus.

|Group|Memory successes/trials|Readout successes/trials|Difference (pp)|Task-cluster descriptive 95% interval (pp)|
|---|---:|---:|---:|---:|
|Clean|8/10|10/10|+20.0|[+0.0, +50.0]|
|OOD|10/20|11/20|+5.0|[-10.0, +20.0]|
|Light|5/7|5/7|+0.0|[+0.0, +0.0]|
|Background|3/6|4/6|+16.7|[-33.3, +66.7]|
|Sensor|2/7|2/7|+0.0|[+0.0, +0.0]|

Clean paired cases:
- Gains: clean_case008, clean_case009
- Losses: none

OOD paired cases:
- Gains: plus_case007, plus_case025
- Losses: plus_case013

Uncertainty is conditional on one trained seed and these exposed cases; intervals omit training-seed/unseen-perturbation uncertainty. Categories cover different task subsets. No population robustness or OOD-near-clean conclusion follows from this pilot.

Examples below are selected by outcome category and case-ID order; they are not unbiased samples or human-reviewed judgments. Full videos remain in the per-case CSV.

## gain: clean_case008
- [Video_memory_consistency, success=False](/path/to/shared/assets/cosmos_visual_alignment/generated_data/alignment/v12/budget1000/outputs/matched1000_attempt0/memory_consistency/seed0/clean/clean_case008/simulator_rollout.mp4)
- [Action_readout_consistency, success=True](/path/to/shared/assets/cosmos_visual_alignment/generated_data/alignment/v12/budget1000/outputs/matched1000_attempt0/action_readout_consistency/seed0/clean/clean_case008/simulator_rollout.mp4)

## loss: plus_case013
- [Video_memory_consistency, success=True](/path/to/shared/assets/cosmos_visual_alignment/generated_data/alignment/v12/budget1000/outputs/matched1000_attempt0/memory_consistency/seed0/plus/plus_case013/simulator_rollout.mp4)
- [Action_readout_consistency, success=False](/path/to/shared/assets/cosmos_visual_alignment/generated_data/alignment/v12/budget1000/outputs/matched1000_attempt0/action_readout_consistency/seed0/plus/plus_case013/simulator_rollout.mp4)

## both_success: clean_case000
- [Video_memory_consistency, success=True](/path/to/shared/assets/cosmos_visual_alignment/generated_data/alignment/v12/budget1000/outputs/matched1000_attempt0/memory_consistency/seed0/clean/clean_case000/simulator_rollout.mp4)
- [Action_readout_consistency, success=True](/path/to/shared/assets/cosmos_visual_alignment/generated_data/alignment/v12/budget1000/outputs/matched1000_attempt0/action_readout_consistency/seed0/clean/clean_case000/simulator_rollout.mp4)

## both_failure: plus_case002
- [Video_memory_consistency, success=False](/path/to/shared/assets/cosmos_visual_alignment/generated_data/alignment/v12/budget1000/outputs/matched1000_attempt0/memory_consistency/seed0/plus/plus_case002/simulator_rollout.mp4)
- [Action_readout_consistency, success=False](/path/to/shared/assets/cosmos_visual_alignment/generated_data/alignment/v12/budget1000/outputs/matched1000_attempt0/action_readout_consistency/seed0/plus/plus_case002/simulator_rollout.mp4)
