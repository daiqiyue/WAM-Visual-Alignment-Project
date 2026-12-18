# Cosmos alignment v3

Run from `/path/to/Conv_AI`. Keep v1/v2 sources, weights, logs and environments intact. GPU code asserts a Slurm compute node. No new credentials or public uploads are needed; assets are already local.

The native-compatible interface is frozen in `common_interface_v3.json`. The eight shared core source files are snapshotted and must be byte-identical across resume. S-VAM additionally snapshots its normalized factory/entry. C0 is the released DiT4DiT LIBERO checkpoint, which previously saw libero_all; new training uses only the frozen LIBERO-10 split.

## Actual evidence

- Root `representation_path_audit.md`, `METHOD_MAPPING_v3.md`, `next_round_report.md`.
- `outputs/interface_audit/status.json`: three seeds, exact native hidden/action parity.
- `outputs/correctness/MODE/lambda0.1/`: four-window fits, gradients, no-leakage and exact restore.
- `outputs/component_gradients/MODE/gradients.json`: each loss/module and actual parameter updates.
- `evidence/data_tests.json`, `correspondence_tests.json`, `all_episode_quality.json`, `evaluation_reset_tests.json`.
- `outputs/pilot/MODE/seed0/`: only saved actual updates/coverage/checkpoints/142-window validation. Intermediate1000/2500 completion is not the complete5000 pilot.
- `outputs/evaluation/MODE/LABEL/`: real simulator observations, actions, initial states, per-trial reset and per-chunk RNG traces.
- `outputs/distillation/seed0/selection_lock.json`: independent generated-target validation selection, made before distilled action training.

## Running and restoring

The batch templates request account ece, QOS coe-ice, partition coe-gpu, one GPU, eight CPUs and64GiB host memory (32GiB for decoder-only jobs), within the16h partition limit. Record actual GPU and Slurm job IDs. Known failed CUDA/EGL nodes are excluded. A30-minute default is a smoke/stage limit, not the requested total experiment budget.

```bash
# Native audit / individual correctness. These outputs refuse or should not be overwritten.
sbatch alignment/v3/run.sbatch audit_interface
sbatch alignment/v3/run.sbatch tests_correctness --mode agra_cosmos

# Fresh full-data seed0 training after the existing correctness gates pass.
# Auto resumes only its own latest.pt; cumulative1000 ->2500 ->5000.
sbatch alignment/v3/staged_pilot.sbatch continued_baseline 1000
sbatch alignment/v3/staged_pilot.sbatch svam_cosmos 1000

# Explicit resume to5000, with enough wall time. Do not relaunch an active run.
sbatch --time=02:00:00 alignment/v3/run.sbatch train --mode agra_cosmos \
  --updates 5000 --resume alignment/v3/outputs/pilot/agra_cosmos/seed0/latest.pt

# Decoder extension only as a separate experiment: selected.pt is already locked.
sbatch alignment/v3/light.sbatch svam_entry distill --updates 8000 \
  --resume alignment/v3/outputs/distillation/seed0/step_04000.pt

# S-VAM always uses the normalized factory, including inference. A generic raw
# factory intentionally fails checkpoint identity rather than silently changing it.
sbatch alignment/v3/run.sbatch svam_entry tests_correctness --mode svam_cosmos \
  --decoupler alignment/v3/outputs/distillation/seed0/selected.pt

# Exposed development only,20 fixed episodes. New run-label preserves attempts.
sbatch alignment/v3/evaluate.sbatch --mode agra_cosmos \
  --checkpoint alignment/v3/outputs/pilot/agra_cosmos/seed0/step_05000.pt \
  --run-label step5000

# Held-out representation use and all30 predetermined native-horizon videos.
sbatch alignment/v3/run.sbatch post_training --mode agra_cosmos \
  --checkpoint alignment/v3/outputs/pilot/agra_cosmos/seed0/step_05000.pt \
  --run-label step5000 --video
```

For a S-VAM development rollout, use `evaluate_svam.sbatch` (same simulator/environment setup, normalized factory). Do not pass a training head or any real future teacher to inference.

## Refreshing tables

These are CPU/read-only accounting operations apart from their v3 report files. They do not train on the login node.

```bash
PYTHONPATH=alignment python3 -m v3.report
PYTHONPATH=alignment:alignment/env_overlay phase1/envs/models/bin/python -m v3.development_analysis
PYTHONPATH=alignment python3 -m v3.write_report
MPLCONFIGDIR=/tmp/researcher_mpl_v3 PYTHONPATH=alignment:alignment/env_overlay \
  phase1/envs/models/bin/python -m v3.plots
PYTHONPATH=alignment python3 -m v3.cache_manifest --hash-files
```

Final protocol files were frozen before training. This development executable does not evaluate the new final protocol. Do not label development scores as final, extend the native horizon arbitrarily, select by final outcomes, combine independent method checkpoints, or call queued jobs completed. Formal three-seed work requires the completed single-seed gate and locked configurations. The measured remaining budget and unrun work must be reported explicitly.

## Formal cohort now running

The completed seed0 development checkpoint selection and every original negative
result are locked in root `pilot_selection_v3.json` and `formal_config_v3.json`.
Formal training uses H100: four entirely H100 seed0 pilots are reused; the three
H200/mixed seed0 paths are rerun independently from C0, alongside all seed1/2.
S-VAM decoder initializations100+seed match their random-decoder controls; targets
remain the same fixed self-generated C0 corpus. Source locks must not be edited.

```bash
# Actual progress, not a claim that submitted or1000-step stages are complete.
PYTHONPATH=alignment python3 -m v3.formal_progress

# This command refuses to create the evaluation gate until all21 models really
# finish5000 updates with exact restore checks. It then locks/evaluates all149
# prescribed cases per model plus a single C0 reference. No final outcomes should
# be read for selection; configuration/checkpoint stages are already fixed.
PYTHONPATH=alignment python3 -m v3.complete_formal_training --submit-evaluation

# Resume only the same weights/protocol/source/attempt. Complete valid timeout
# episodes are retained; an interrupted trial is archived and repeated in full.
sbatch alignment/v3/formal_evaluate.sbatch --mode agra_cosmos --training-seed 1 \
  --checkpoint alignment/v3/outputs/formal_training/agra_cosmos/seed1/step_05000.pt \
  --run-label attempt0 --resume
```

The new evaluator completed a real four-episode **exposed development** smoke;
its full final-case gate was tested to reject evaluation before formal training
completion. Actual final submission and completion states are recorded in
`evidence/formal_evaluation_submissions.json`, `evidence/formal_results_progress.json`
and root `STATUS.md`; a submitted job is not a completed evaluation. Final149 cases comprise50
new clean initializations,10 exposed paired clean references, and89 new Plus
variants. Report new clean separately from paired references and preserve the
single missing third light variant; these scores are not the full benchmark.

The event-driven CPU dependency finalizer is running (`evidence/pipeline_jobs.jsonl`).
It waits for actual Slurm tails without occupying a GPU, checks all21 completed
checkpoints, dispatches22 final evaluations, and aggregates only after all3278
valid trials exist. On TIMEOUT/NODE_FAIL/PREEMPTED it may resume a final-evaluation
attempt at most twice, preserving every complete success and timeout. It does not
undo user cancellation, change model/protocol/configuration, or count a resource
error as a policy failure. Concrete errors/next commands go to
`evidence/pipeline_attention.json`. Training failures require diagnosis, not a
silent fallback/freeze or unlogged rollback.

The current evaluator smoke is `exposed_smoke_state_recording` (4/4 completed).
The Plus wrapper only records the actual simulator state after the original10
warmup steps; it adds no physics calls. Both observed clean/Plus pairs had exact0
state difference. Old Plus development logs lack full states, so old clean/OOD
gaps are not inferred from index labels. The formal aggregator leaves a gap empty
if full-state pairing cannot be verified.

## Official final-scene resource repair

The initial22 formal jobs completed all60 clean trials each, then stopped before
the first Plus policy trial because the new final list referenced official scene
assets absent from the old development-only extraction. This is an infrastructure
error, not a policy failure. `prepare_final_assets.py` reads the original pinned
official ZIP by ranges, preserves every existing asset, and records191 verified
dependencies for62 distinct scenes; only8,315,813 new bytes were added.
Preflight job6627555 actually initialized and rendered both cameras for all89
locked Plus cases without loading a policy or producing success scores.

`inspect_formal_clean.py` independently checked all1320 completed clean trials,
source/checkpoint contracts, reset files and every chunk seed. Results are root
`formal_clean_only_statistics_v3.csv`, with50 new initializations per seed kept
separate from10 exposed paired references. These files are explicitly incomplete
formal results and contain no imputed OOD scores. The before-repair clean-file
hash manifest and all original failure status files are retained.

`resume_after_asset_repair.py` has resumed the unchanged22 evaluations with
explicit `--resume`, keeping complete clean trials and archiving incomplete Plus
attempts. Do not relaunch live jobs. Actual submission history is in
`evidence/asset_repair_resolution.json`; the CPU completion chain is in
`evidence/pipeline_jobs.jsonl`. No model, evaluator source, final case, or selection
rule was changed after viewing final outcomes.

## Completed formal cohort and CPU analysis

All22 policy/reference evaluations completed149 trials each:3278 valid trials.
The last four renderer exits were resumed on other H100 nodes without changing
the locked evaluator, policy, checkpoint, or protocol. Their original errors and
partial trials remain intact. Node/GPU correlation is recorded; the underlying
driver/renderer cause is still unknown.

```bash
# CPU only: audit source/checkpoint hashes and every completed trial, actual
# action array and chunk seed; verify all1320 pre-repair clean files unchanged.
PYTHONPATH=alignment phase1/envs/models/bin/python -m v3.analyze_completed_formal

# Export the preplanned paired intervals and actual per-seed differences.
MPLCONFIGDIR=/tmp/researcher_mpl_v3 PYTHONPATH=alignment \
  phase1/envs/models/bin/python -m v3.plot_formal
```

Authoritative results: root `formal_seed_statistics_v3.csv`,
`formal_by_seed_v3.csv`, `formal_paired_differences_v3.csv`, and
`formal_results_v3.json`. The independent audit is
`evidence/formal_final_integrity.json` (3278 episodes,136405 chunks).
`formal_credibility_checks_v3.csv` preserves the planned bootstrap unchanged and
adds explicitly **post-outcome supplemental** task sign-flip tests for all six
pairs, with Holm adjustment. These tests assume task sign exchangeability and
do not replace the pre-specified conditional intervals. AGRA has the strongest
limited positive signal versus continued training; broad or strong statistical
robustness claims are not established. S-VAM/Robust show no clear benefit versus
their structural controls. Human semantic failure labels remain pending.
