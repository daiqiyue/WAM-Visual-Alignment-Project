# Cosmos visual alignment experiments

The published DiT4DiT LIBERO checkpoint is C0. Its prior training used
`libero_all`; subsequent optimization here uses only the frozen LIBERO-10
subset (20 training episodes, 60 windows, ten held-out validation episodes).
The three adaptations start independently from C0 and retain its action DiT,
normalization, two cameras and simulator interface.

Read the root `STATUS.md`, `METHOD_MAPPING.md`, and `RUN_PLAN.yaml` before
continuing. `results.csv` and `report.md` distinguish completed experiments,
failed v1 optimization checks and pending evaluations. Formal results are
bounded subsets, never full benchmark scores.

Run commands from the project root. GPU work must use Slurm. These commands
reuse the isolated existing environment and verified weights:

```bash
# One seed0 pilot branch, after its own optimization100 checkpoint exists:
sbatch alignment/scripts/pilot_branch.sbatch agra_cosmos
# Additional seeds, after all six seed0 pilots have completed:
sbatch alignment/scripts/multiseed_train.sbatch agra_cosmos 1
# Freeze choices once, after all 3 seeds have both candidates:
python3 alignment/scripts/select_checkpoints.py
# Clean inits0/1 per task +30 disjoint official Plus Long variants:
sbatch alignment/scripts/formal_evaluation.sbatch agra_cosmos 1
# Refresh completed-only tables:
python3 alignment/scripts/summarize_results.py
```

`formal_protocol.json` fixes data, seeds, budget, candidate checkpoints,
selection criterion, clean initial states and disjoint Plus scope before testing.
`checkpoint_selection.json` is immutable and hashes selected checkpoints.
Evaluation verifies the lock; do not reselect or tune against formal successes.

Every training program runs relevant leakage/gradient checks and a complete
save-load-next-update comparison. Delta checkpoints contain changed parameters,
optimizer, scheduler, RNG and sampler position. Use `--resume` on that method's
own `latest.pt` and matching `--seed`; cross-method/seed/C0/data mismatches fail.
Immutable common files live in `configs/C0.json`, `data_manifest.json` and
`evaluation_manifest.json`. `configs/paths.yaml` lists project-relative roots.
Vendor commits, teacher revisions and exact mappings are recorded in the root
method document and asset manifests. Native C0 staging uses job-private `/tmp`
and full SHA verification, leaving original files untouched.

Formal clean includes the matched init0 for visual OOD gaps and a new init1 per
task,20 episodes total. This correction was recorded before any formal outcome;
the original proposal is archived in evidence.

The matched-noise post-training future-video review is
`outputs/posttraining_future_review/three_tasks_all_models_slow.mp4`: C0 and
continued training above Robust-WAM and AGRA, with recorded reference below.
Each panel contains both cameras. S-VAM freezes the C0 video model. Fivefold
slow playback covers a nominal 0.4s future after no-op removal. Predictions
never receive recorded future frames. The original C0 side-by-side review is
`outputs/future_review/three_tasks_slow_comparison.mp4`.

Do not install into other environments, download unrelated WAMs, delete unique
weights/results, expose credentials, or upload assets publicly. Failed rendering
attempts remain infrastructure records. Simulator timeouts are policy failures;
manual semantic failure labels remain pending until visually reviewed.


For an incomplete infrastructure attempt, archive the original output first and
use `formal_resume.sbatch MODE SEED ABS_ARCHIVE_PATH`; it reuses all already-valid
results, including policy failures. `formal_isolated_recovery.sbatch` additionally
keeps the same policy in a parent process and starts a fresh simulator per
remaining trial. It must pass the bitwise IPC action test before executing new
cases. This compatibility layout is recorded separately; it changes no model
weights or case definitions. Do not rerun a completed trial to select a better
outcome. Review the actual per-case retry history and resource budget first.

The first isolated Robust seed0 Plus phase had an incorrect parent call-counter
reset. Its seven raw results were uniformly invalidated and archived, including
both successes and failures. Corrected job6617558 logs and checks every action
chunk's original noise seeds. Its valid clean20 are reused. See
`evidence/isolated_plus_seed_preflight.json` for the correction history.

Final checks and source export use CPU only:

```bash
python3 alignment/scripts/audit_delivery.py --require-complete
python3 alignment/scripts/collect_costs.py
python3 alignment/scripts/summarize_results.py
python3 alignment/scripts/build_delivery_patch.py
```

`evidence/delivery_audit.json` checks the18 selected checkpoint hashes, locked
inference sources, exact next-update restore results, teacher cache hashes,
frozen cases and all corrected action-chunk seeds. `resource_usage.csv` separates
direct training allocations from evaluation/recovery costs; sampled full-job
memory differs from action-stage allocator peaks. Formal variants are now
exposed test data. Do not tune against these scores or reselect checkpoints;
any further tuning needs a new untouched evaluation split.
