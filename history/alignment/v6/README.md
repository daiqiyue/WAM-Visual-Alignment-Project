# v6: multi-depth scratch action head and Theia alignment

This is a new development branch. V3/v4/v5 checkpoints, results and protocol files
are read-only. C0 video weights previously saw `libero_all`; all new policy
training uses only the existing LIBERO-10 episode split. The exposed v3 final
rollouts are not used for model or checkpoint selection.

The user selected Theia as **a replacement AGRA alignment teacher**, retaining
Cosmos. It does not replace the Cosmos VAE or inject real future features into
the policy.

## Architecture

- Capture Cosmos post-block outputs at zero-based layers
  `[0,4,8,12,15,19,23,27]` in the same native high-noise current-plus-future pass.
- Eight native action cross-attention layers read these depths one-to-one. The
  native alternating self-attention blocks, action PE, proprioception, 8-action
  horizon, mask, action statistics and 4-step Euler sampler remain.
- Construct the entire action DiT, encoders, decoder, action PE and bridge from
  random initialization. All its weights train in FP32 under BF16 CUDA autocast.
  No released action weights or old method adapters are retained. Matched arms
  use the same initialization hash.
- A shared compact bridge uses input LN, 2048→256, four transformer blocks and
  256→2048. This is an explicit resource adaptation. The action DiT remains native
  DiT-B with eight alternating cross/self pairs, rather than the original AGRA
  1024-wide/32-head architecture. Do not label this a complete paper reproduction.
- AGRA aligns actual action-path H8 with frozen patch targets at RGB offsets
  `[0,2]`. The two views are encoded separately and assembled in native
  `[time,row,external_left+wrist_right,channel]` order. Video rank8 Q/V LoRA remains
  trainable; action, video FM and auxiliary losses are retained.
- DINOv2 and Theia both provide 768-D patch targets. DINOv2 uses the historical
  448→32→14 pipeline; Theia CDiV uses its pinned official preprocessing and native
  224→14 grid. These unavoidable preprocessing differences must be disclosed.
- S-VAM retains the selected seed0 8000-step H17 decouplers and current teacher
  references. Their self-generated semantic/geometric predictions feed the
  existing residual QueryFusion at every selected video depth, before the shared
  bridge. The fusion is shared across depths and is newly trained. Video and
  decouplers are frozen. A matched untrained-decoupler structure control is kept.

## Arms and controls

`singlelayer_baseline`: new head/bridge, H17 repeated at all eight reads, video LoRA.

`multilayer_baseline`: new head/bridge, eight depths, video LoRA, no alignment.

`agra_dinov2` / `agra_theia`: same initialization and update scope as multilayer
baseline; only frozen teacher targets differ between the two AGRA arms.

`multilayer_frozen`: eight-depth head/bridge training, frozen video.

`svam` / `svam_structure_control`: frozen video and decoder, eight-depth fusion
and full head training. These are independent of the AGRA branches, not cumulative.

## Execution and limits

CPU tests run with `PYTHONPATH=alignment:alignment/env_overlay
phase1/envs/models/bin/python -m v6.test_cpu`. They check routing/gradients,
time-view mapping, exception cleanup and bridge restoration.

GPU smoke: `sbatch alignment/v6/run.sbatch --modes MODE --label ATTEMPT
--small-fit --updates 64`. Every attempt records actual GPU, updates, losses,
coverage, sampled actions and exact next-update restoration. It refuses overwrite.

The initial seed0 smoke, bounded pilot and locked24-trial development evaluation
completed in **6011 allocated GPU-seconds (1.670 hours)**, below that stage's
2-hour ceiling. No formal evaluation is scheduled.
Pilot scheduling follows correctness and measured throughput. Small-fit cases
are four predetermined train windows; the task-balanced sampler visits every
eligible episode within each task before that task's episode cycle repeats, while keeping the
existing episode-disjoint validation. The fixed development validation has
20 windows: first episode per task at 25% and75%. These are diagnostic scores,
not the entire original validation set and not control success rates.

GPU smoke6834639 completed all seven64-update arms, with the same fresh167,287,560-
parameter head/bridge, nonzero action gradients, actual four-step sampling and
exact next-update restore. Its actual allocation was1013seconds on one H100.
`evidence/smoke_complete.json` records every shared checkpoint path and test.

The baseline-only capacity diagnostic continues its own64-step smoke to512 total
updates on the same four windows, without changing hyperparameters. A predeclared
50% train-probe reduction is a basic fitting gate, not proof of convergence.
One CPU dependency job records the result, and submits the separate500-update
three-arm full-data pilot only if that gate passes. Pilot arms restart from the
common C0/fresh-head initialization, not from the capacity checkpoint. All three
GPU job time requests together are bounded by2GPU-hours. Details are in
`evidence/fit512_plan.json`, `evidence/jobs.json`, and `evidence/pilot_gate.json`
once the gate has actually run. The gate and three500-update arms completed.
Each pilot visited all308 eligible train episodes and500 distinct windows.

The locked four-task development subset is complete: all three500-step arms
scored clean0/4 and Plus0/4. All24 are valid520-step policy failures, not
infrastructure errors. Exact initial physics/input pairing and trial reset/seed
checks passed. This control floor cannot establish a teacher robustness effect.
See `closedloop_report.md`, `closedloop_by_case.csv` and `control_gallery.html`.

## Separate baseline training-adequacy continuation

Before expanding teacher or S-VAM training, only the joint multilayer baseline
continues its own500-step full-data checkpoint to5000 steps. It does not inherit
the four-window capacity checkpoint. No architecture, teacher, objective, LR,
normalization or sampling protocol changes. The same20-window validation is
measured at1000/2000/2500/3500/5000 and those checkpoints remain immutable.
Four previously fixed clean cases (tasks0..3, init0) run only after successful
training and exact restore. This is a clean adequacy diagnostic, not a matched
5000-step comparison with the still500-step teacher arms.

The additional stage is separately budgeted: one H100 for at most135 training
minutes and25 control minutes, at most2h40m total. Measured mean optimizer step
is1.038s; estimate including I/O, validation and staging is1.9–2.4GPUh. No further
training is submitted automatically. `evidence/adequacy_plan.json` fixes the
sources, checkpoints, validation times and cases before continuation. Actual
states are in `evidence/adequacy_jobs.json`, `adequacy_progress.json` and the
per-attempt status; queued/running is never completion.

Main entries: `STATUS.md`, `RUN_PLAN.yaml`, `METHOD_MAPPING.md`, `report.md`.
Actual job/attempt metadata live in `evidence/` and `outputs/`.
Latest measured adequacy curves and the pending-branch decision are in
`adequacy_latest.md` and `evidence/adequacy_loss_snapshot.json`; CPU figures are
`figures/adequacy_validation_loss.png` and `figures/adequacy_training_loss.png`.
These are timestamped snapshots while the5000-step job is running, not final
success rates. Raw points are retained in the correspondingCSV files.

## Storage (user update)

Code, environments, source snapshots and logs remain in personal project space.
Model/data/cache assets are relocated under the authorized team shared storage
`/path/to/shared/assets/cosmos_visual_alignment`.
Checkpoints are under its `checkpoints/cosmos_visual_alignment` sibling. Original
paths remain usable through symlinks. `storage.json` records the final roots and
new v6 checkpoint saves write directly to shared storage, with a local alias.
`evidence/storage_migration*.json*` preserve the per-file SHA256 verification and
actual relocation state. Project source and personal credentials stay local;
the pinned third-party Theia loader/license remain part of its model asset bundle.

Primary sources: [AGRA paper](https://arxiv.org/html/2606.12217v1),
[official Theia repository](https://github.com/rai-opensource/theia),
[Theia CDiV model](https://huggingface.co/theaiinstitute/theia-base-patch16-224-cdiv).
No official AGRA code release was established from the linked project page.
