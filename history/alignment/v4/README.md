# Cosmos visual alignment v4 — executed mechanism analysis

This directory analyzes the **completed** v3 comparison. There are21 trained models,22 evaluated models/references and3278 valid historical final episodes. The old18/22 snapshot is not an outstanding job list. Do not submit more v3 final jobs.

The entrypoint instruction is `/path/to/Conv_AI/Codex_Cosmos25_v4_After_Completed_Evaluation.md`. This is a separate logical experiment directory; no Git branch claim is made in this non-Git workspace. Historical v3 code, checkpoints, results and protocol are reused without mutation. `plan.json` locks their hashes, diagnostic sample selection and budget before video/model inspection. The v3 report and status snapshots are archived in `evidence/v3_*`.

## Read the completed evidence

- `concise_v3_findings.md`: original per-seed counts, micro/macro, paired-clean scope, controls, statistical caveats and costs.
- `v4_analysis_report.md`: actual new mechanism results, unresolved explanations and correction decision.
- `mechanism_diagnostics.json`: full structured results, source paths/hashes and descriptive distributions.
- `paired_case_review.csv`: all40 Plus discordant comparisons and70 same-seed common-background-failure groups;26 predeclared rows visually reviewed, all others explicitly unreviewed. `clean_discordant_cases.csv` separately lists all13 clean discordants, without adding a posthoc visual-review selection.
- `review_gallery/index.html`:26 existing-video contact sheets plus10 clean/background initial-visibility comparisons. **Agent-assisted**, not human annotation. Nine fixed sampled steps do not establish the exact first divergence. Common-failure sheets show AGRA, continued and frozen; metadata establishes failure across all7 settings, not visual inspection of all7 videos.
- `correction_plan.md`: final decision whether to start the one permitted correction. No new policy training occurs in the diagnostic programs.
- `evidence/jobs.json`, `slurm_accounting.txt`, `progress.json`: submitted commands, real states and GPU allocation cost. `submitted_not_complete` is only the original submission state; current states come from Slurm.

## What actually runs

`replay_pairs.py` replays already-recorded C0 executed actions from the **old development** inputs, without loading a policy or computing new success rates. All30 pairs check full simulator states, proprioception, instruction and camera extrinsics/intrinsics at offsets0/2/4/6/8. A pair enters invariance analysis only if all checks pass.

`diagnose_agra.py` loads one frozen seed0 policy at a time (frozen, continued, AGRA), uses identical video/action noise and original preprocessing, and measures action-path post-block8/17 current/future tokens in both cameras. It measures teacher stability, actual normalized and physical/executed action changes,20 episode-disjoint validation projector readouts against repeat-current, and4 separately normalized train-window alignment/action gradient comparisons. Gradient diagnostics never update weights. Fixed future Gaussian noise can inflate future-token similarity; it is not evidence of future semantics.

`diagnose_svam.py` reuses the original generated-target-trained decoupler. It changes only future-time semantic or geometry outputs, preserving current-time outputs, the other branch and raw video. Repeat-predicted-current, repeat-online-current and time-reversal replacements are RMS-matched for each time/view. The program measures fusion contributions and4 branch gradients. Online current references enter the decoupler; they are not an independent direct fourth fusion input. No real-future teacher replaces the self-generated distillation targets.

`diagnose_robust.py` reproduces the native four-step sampler exactly and compares raw queries/head outputs against noisy-GT-action conditions at the **same** action-noise times1/.75/.5/.25 and identical epsilon. Future teachers are extracted only after sampling and enter analysis, never query inputs. It measures absolute and delta prediction, within-view time shuffle, camera separation and sampled/demo action differences. Fixed ridge probes use20 train episodes/40windows and10 separate validation episodes/20windows,264 inputs, train-only standardization, one lambda1, no validation tuning. A negative small probe is not proof that no information exists.

Only bounded query samples are cached; no whole-dataset multilayer video hidden-state cache. Teachers use the existing local weights and original v3 preprocessing in a separate v4 cache. Models are loaded serially; GPU operations run only under Slurm.

## Actual execution and reproduction

Actual submitted job commands are saved in `evidence/jobs.json`, with model-specific outputs under `outputs/diagnostics/<mode>/<jobID>/`. The initial fixed-action replay job is6633627; baseline/AGRA diagnostics6633685–6633687; S-VAM6633784; Robust6633785. Logs are `evidence/job-<jobID>.log`. The H100 template uses the verified account`ece`, partition`coe-gpu`, QOS`coe-ice`,8CPU/64GB and excludes the previously audited bad nodes. Node-local C0 staging copies already-owned weights, without downloads.

CPU aggregation of already-executed evidence:

```bash
cd /path/to/Conv_AI
phase1/envs/models/bin/python -m alignment.v4.finish_reviews
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLCONFIGDIR=/tmp/researcher_v4_matplotlib phase1/envs/models/bin/python -m alignment.v4.analyze
phase1/envs/models/bin/python -m alignment.v4.write_report
phase1/envs/models/bin/python -m alignment.v4.status
```

`status` queries Slurm accounting; it never submits jobs. `analyze` refuses to claim completion until all5 model diagnostics actually have a completed result. `prepare` and diagnostic GPU jobs are not needed to regenerate the report; do not rerun them just to view existing findings. Gallery generation only decodes existing videos on CPU.

## Scope and remaining unknowns

V3 final is exposed for every v4 model change. These final videos support descriptive case analysis, while all new model inputs use old development or locked train/validation episodes. There are no new final-control scores. Same-state sensitivity, feature similarity, learned teacher targets and action changes do not establish OOD success. Raw-query probes and single-seed diagnostic samples do not identify a unique causal mechanism. Report human confirmation, new-task generalization, full LIBERO-Plus coverage and current-versus-future causal attribution as unverified.
