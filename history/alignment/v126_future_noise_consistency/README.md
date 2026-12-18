# Clean-only consistency across future video noise

The native DiT4DiT action head can receive different latent predictions for the same camera observation. This candidate trains the action decoder to predict similar continuous action velocities when only the unobserved video-noise slots are resampled. Both arms start from the same native 5k weights and AdamW state. Both see the same clean LIBERO-10 windows, carry the existing supervised action and video flow-matching objectives, and use the alternate future-noise draw in the action loss. The candidate adds a masked velocity MSE at weight 0.1 to a detached canonical-draw target from that same policy. Ground-truth future RGB remains restricted to the standard video training target. The deployed policy retains the one-draw 784-token path and the original action head.

## Qualification and recovered implementation

The first H100 run 7191404 stopped with zero optimizer updates. Its planned proof found that calling `prepare_current` with a second seed also changed the current VAE latent. The pinned released `Cosmos25.prepare_latents` samples the VAE posterior and draws future noise using the same generator. The earlier v124 inference consensus therefore ensembles joint video-conditioning seed changes. It still uses identical observed RGB and identical action sampling seeds. Its recorded closed-loop scores remain valid under that recipe.

The recovered v126 implementation shares the original prepared conditioning across both branches and independently replaces noise only at unobserved positions. The actual GPU proof checks same masked observed latent, same noised actions and time bucket, different future noise, repeat determinism, equivalence to the standard original action loss, and nonzero gradients to video LoRA. It also tests exact transient parameter, optimizer, RNG and physical-action recovery. The two smoke arms each plan 32 updates. The validation set is 20 fixed held-out clean windows, two per task. Smoke results establish implementation behavior and limited clean stability.

## Full-data and evaluation scope

The CPU controller independently verifies the smoke. The predeclared clean limits compare loss with the matched FM arm and control error with both that arm and the starting checkpoint. Once qualified and within the 400 GB total course allocation, two arms independently train 5,000 new updates from that same 5k checkpoint with all 308 clean training episodes in the schedule. Each arm selects between 7,500 and 10,000 cumulative steps using its native single-draw action flow-matching loss over 142 clean windows in 71 held-out episodes. The plan pins the same 20 clean and 120 previously exposed Plus development cases for a downstream direct closed-loop comparison. The separate final Plus cases stay sealed. Qualification and training contain zero Plus inputs.

[Corrected locked plan](plan.json) · [Original zero-update attempt](attempt_7191404/plan.json) · [Slurm submission](submission.json) · [Production controller](production/dispatch.json)

## Completed H100 qualification

Job 7191518 completed in 218 allocated seconds. Each arm executed 32 matched updates on 32 windows from 32 training episodes, with exact transient checkpoint restoration. The corrected forward preserved the observed latent and action diffusion inputs exactly, varied future video noise, and produced a different action velocity. The auxiliary gradient reached video LoRA with measured norm 0.013188 on the first candidate update. Coupled v124-style seed changes altered the masked observed latent by RMS 0.000306 on the checked sample.

| Held-out 20 clean windows | Native action FM | Native sampled action MAE | Paired continuous velocity MSE |
|---|---:|---:|---:|
| Shared starting point | 0.0051426 | 0.0123490 | 0.0016114 |
| Matched action/video FM | 0.0051493 | 0.0123694 | 0.0014936 |
| Additional future-noise consistency | 0.0051723 | 0.0123637 | 0.0016927 |

The candidate's clean action errors satisfy the locked engineering gate. Its measured velocity disagreement is 13.3% higher than the matched control after 32 updates. This small run gives no evidence of reduced disagreement or improved Plus control. The full comparison uses the predeclared 308-episode schedule and still depends on live capacity and scheduler admission. [Actual measured proof and all updates](GPU_7191518/completed.json)

The clean-window readback found lower velocity disagreement in 10 of the 20 windows and higher disagreement in the other 10. The paired median increase was 0.00000057, while the mean increase was 0.00019908. Larger increases raised the mean. The hardware and restoration gate remains separate from this optimization result. [Paired validation audit](GPU_7191518/paired_validation_audit.json)

The independent clean gate passed, and the live course-storage scan including all tracked reservations passed at 399,328,915,686 B of 400,000,000,000 B. The two 5,000-update runs were submitted as 7191645 (matched FM) and 7191646 (future-noise consistency). Both were pending at this snapshot. The direct evaluator is live on CPU step 7190693.14 and will select checkpoints from independent clean validation before running fixed clean and Plus trials. [Production admission](production/plan.json) · [Actual jobs](production/dispatch.json) · [Closed-loop controller](development/dispatch.json)
