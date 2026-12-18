# Recorded-action replay and canonical-clean rendering qualification

This is an infrastructure qualification for one deterministic development case:task0/plus_case001, the first of all10 background cases ordered by task. It was not selected by success. The complete original304-step command array is read-only. No policy model is loaded, no action is resampled, and no old result/checkpoint/protocol is modified.

The existing CPU contact fixture actually passed:official MuJoCo2.3.7 C mj_copyData copied current data, all30 checked cached fields matched, and destination mutations did not alias back to the source. The local Python binding lacks this API, so the pinned installed C library/header are used directly. This is not yet proof that the full robot counterpart works.

Two fresh subprocesses reproduce the original Plus initialization,seed7,and10 settling steps. Both execute exactly the saved commands. One pass has no probes. The other creates an independent canonical base-task renderer and copies the full current MjData at pre-action0/64/128. It does not forward or time-step the source at capture. RNG state is preserved around canonical creation and rendering. Model physics/names/layout/cameras must match, source state must stay unchanged, and canonical initial RGB must match the existing real clean trial.

The independent CPU reader must verify all305 states from both complete replays, all captured perturbed RGB and proprio, and the recorded termination. Original beyond-initial states were not saved, so control/probe replay identity cannot prove bit-identical original full trajectories. Qualification of task0 is not qualification of all10 tasks.

Simulation-only steps and allocated GPU time are recorded separately. Two action replays are not two new independent policy successes. No development trajectory is admitted to training. A future clean-input branch, if justified and separately locked, would be a new development intervention and would not enter the old formal result table.

Entries:evidence/plan.json,CPU_contact_fixture.json,submission.json;outputs/status.json;outputs/control/result.json;outputs/probe/result.json;evidence/completed.json. Missing evidence means not measured. The --check-only startup message refers to source/CPU-fixture admission,not completed robot replay/rendering qualification.

Primary code stays in personal scratch;logs,raw replay states,rendered images and source snapshots use the shared course storage links. New GPU work runs only inside the assigned Slurm job. Actual result remains pending until the GPU and CPU jobs end successfully and the evidence is inspected.

Operational retry2 preserves attempt1, which failed before simulator construction due to omitted ImageMagick environment variables. Same case, commands, captures, checks and CPU fixture code; only existing environment settings and versioned paths change.
