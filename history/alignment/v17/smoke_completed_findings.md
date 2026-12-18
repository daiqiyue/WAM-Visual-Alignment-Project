# v17 smoke completed

Two GPU jobs6896793/6896799 completed636 seconds each, each containing both arms of one trainingseed (four independent C0 models ×16 optimizer updates). Actual new allocation cost1272 GPU-seconds, not four times636. CPU6896794/6896800 admitted all models. The same-seed action/bridge initialization hash,16 sample IDs and augmented pixels match exactly across arms; all20 initial validation window values are also identical to seed0 functional C0. Random adapter hashes differ acrossseeds intentionally.

All336 trainable tensors and optimizer finite; actual native sampler and restored next-update parameters/all losses exact; locked checkpoint equals the checkpoint used by restoration for all payload fields. Gradient/input checks preserve future Gaussian slots with no real future entering action inputs. Teacher absent. No policyrollout or robustness result produced by this smoke.

Four full5000 jobs6896795/6896797/6896801/6896803 are permitted only after corresponding CPU admission completes. Every fullmodel loads fresh C0, never smoke parameters; first16 must exactly replay own smoke.160 old-development rollouts wait for all four full admissions. Seed0's80 trials reused;140 reservednotrun. No automatic10k/20k extension.
