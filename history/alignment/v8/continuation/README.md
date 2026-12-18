# Matched4000-step continuation: execution and evidence

Training job6859750 completed each v8 arm from its OWN original2000-step checkpoint
to total4000, with the recipe unchanged. Both exact restoration and native inference
checks passed; actual allocation9832GPU-seconds. Training evidence is in training4000_findings.md; completed80-trial results are in completed_findings.md. See ../budget_revision_after_smoke.md
for the measured-speed revision and the preserved smokeTIMEOUT. The completed
2000-step80-trial results in ../completed_findings.md remain immutable and distinct.

This directory holds only new analysis/evaluation outputs. Checkpoints continue
under ../outputs/continuation4000_attempt0, physically in team shared checkpoint
storage. Plot/video assets are routed to team shared asset storage. Code/logs stay
personal; no public upload occurs.

- CPU import preflight6859941 completed: existing v8 runtime and native trial/
  renderer bindings are exact; CUDA was not initialized. Mechanical helper forks
  and their source hashes are recorded in evidence/verified_helper_adaptations.json.
- A live test while training is RUNNING confirms the completion gate rejects
  premature control submission before torch import: evidence/live_gate_test.json.
- CPU completion gate6860016 completed80seconds and passed. It checked actual
  scheduler state/accounting, both4000-step payloads, exact next-update restore,
  native inference, source snapshots, episode separation, paired sampling and
  exact16-update reproduction against the verified smoke components.
- Only a passed gate admits the unchanged40 exposed development cases per arm:
  all10 tasks,10clean+30 officialPlus perturbations,80 new trials maximum.
  It retains the native four-step sampler/horizon/reset/RNG contract and never
  retries a genuine520-step failure. Reserved140 heldout cases are not used.
- CPU report6860017 completed23seconds with14 measured validation points. Its actual loss curves include
  the inherited2000 prefix once, excluding discarded smoke updates. Missing new
  validation points stay missing; scheduler completion is recorded separately.
- Evaluation6862106 completed80/80, CPU6862107 completed9seconds and figures6862398 completed14seconds. The summary retains incomplete
  results as unavailable, verifies all matched starts and reports gains AND losses.
  compare_stages.py reuses completed2000 trials without rerunning policies; a
  cross-budget change is not attributed to alignment alone.

Follow evidence/pipeline_jobs.json and the actual job/status files. Do not submit
duplicate jobs merely because a monitoring request times out. If a prepared control
protocol lacks a confirmed submission ID, inspect the live scheduler/comment before
using the explicit --submit-prepared recovery option.

Task numbering differs between the data manifest and benchmark. Use
../task_index_mapping.csv when relating per-task validation losses to rollout
cases. A4000-step point is an adequacy diagnostic, not a locked formal checkpoint;
new formal/multiseed work still requires independent validation/configuration lock.

Known entry points: learning_progress.md and figures/ appear only after the CPU
report actually runs; closedloop_report.md, control_gallery.html and case CSVs
appear only after actual evaluation/summary. Their presence alone is not completion.
