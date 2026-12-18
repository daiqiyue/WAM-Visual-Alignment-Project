# Evaluation mapping

| Item | Required evidence | Current status |
|---|---|---|
| Full fresh head training | v111final20k + independent CPU proof | running / not completed |
| Actual GPU deployment | Exact restored FP32 weights;32 reader calls;2352×160 memory;positions0–7;pre/postfreeze actions exact | not run |
| Current-only RGB input | Canonical current fixture with no future fields; native future-noise latent slots retained | CPU contract passed; new final-model GPU deployment not run |
| Original rollout protocol | Canonical RGB/physics, raw initialization, reset/cache/RNG, all executed chunk seeds | CPU contracts passed; new trials not run |
| Clean qualification | All20 fixed cases, audited outcomes, threshold18/20 fixed before results | not run |
| OOD | All120 fixed exposed lighting/background/noise cases, same final model | not run; no automatic submission |
| AGRA/S-VAM | This is a frozen-C0 fresh-head baseline only | actual method integration remains open |

Different architecture/freeze/exposure/LR from v107 prevents a single-loss causal comparison. No old result is relabeled as a new model result, and no Plus image/operator is added to training.

2026-11-20 actual update: v111full20kGPU_CPUtraining, v112realGPUdeployment/reset/IPC and20cleanCPUverification are nowcompleted,18/20successes. The earlier table is historical. OOD120submittedbutnotrun; AGRA/S-VAMactualintegration remainsopen. Differentarchitecture/freezing/batch/exposure/LR prevents single-loss attribution. [Current result](clean_findings.md).
