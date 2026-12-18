# Cosmos visual alignment v5 — training sufficiency and future-branch control

Workspace: `/path/to/Conv_AI`. Read root`STATUS.md` and `evidence/progress.json` for actual states. A submitted/running job is not a completed rollout. No v3 final rerun, model training, teacher replacement, precision change or architecture search is part of v5.

## Deliverables

- `learning_progress.md`, `learning/*.csv`, `learning/summary.json`, `figures/*learning*`: all measured distillation/action/alignment points and unavailable fields; costs are separated from total v3 cost.
- `method_fidelity.md`: original-paper/official-code differences and action-adapter matching. These are Cosmos adaptations, not full original-paper reproductions.
- `svam_closedloop_ablation.csv`: all120 new valid trials once completed. `closedloop_paired_changes.csv` lists every intervention response, including both lost and gained successes.
- `closedloop_summary.json`: raw success counts and paired cases, separate clean/OOD; no generic significance claim.
- `fusion_precision_native.csv`, bounded saved fusion tensors and `learning/fusion_parameter_progress.json`: exact fusion location, output norms and actual representable changes. Small RMS or FP32 differences alone do not prove a fault.
- `v5_findings.md`: simple Chinese findings and limits.
- `course_report_draft.md`: English report integrating historical v3, exposed v4 diagnostics and the new exploratory v5 evidence.
- `conditional_next_step.md`: one bounded decoder continuation plan, explicitly **NOT RUN**.
- `review_gallery/index.html`: links to all120 actual simulator videos, no success-only selection.

## Immutable setup

`plan.json` was fixed before any new model result. Two exact seed0/5000-step formal checkpoints are restored: `svam_cosmos` and `svam_structure_control`. Released C0 sawlibero_all; our post-training split remainsLIBERO-10 only. Each trained policy has its own action LoRA; full original action-head weights remain frozen.

Cases come only from`development_protocol_v3.json`: cleaninit0 once per task, and one of that task's three old OOD categories bytask_index%3. This reproduces the old development evaluator's rotation without considering outcomes.20cases total. New v3 final cases/outcomes are not used to select models, checkpoints or cases.

The three conditions are native, repeat_predicted_current and reverse_future_time. Both predicted semantic and geometry futureT1..4 are replaced together. T0 predictions, camera ordering, online current references and raw video are preserved. Replacements use the exact v4 per-time/per-view RMS matcher. Fusion may consequently change any final memory token; preserving predictedT0 does not mean final fusedT0 must be identical. Intervention occurs after decoding, consumes no RNG and accesses no future observation/action/state.

The original native policy execution, action normalization,8-action replanning,520-step limit, simulator wrappers, image rotation and renderer/parent transport are reused. Every trial resetscounter, referencecache and RNG; immutable prompt cache is only keyed by instruction/frozen text weights. Chunkvideo/action seeds are7+i/8+i. Full starting physics and first RGB/proprio/instruction equality are checked across conditions and models. Later states can diverge. First8 planned commands share their generating initial observation; longer common-prefix action differences are descriptive/state-confounded.

## Actual jobs and budget

`evidence/jobs.json` contains exact submitted commands.6654788 ran the first fixed case's3conditions and is included in120;6654876 resumes the remaining S-VAM cases without rerunning completed trials;6654900 runs the structure control after it. All use oneH100 under account`ece`, partition`coe-gpu`, QOS`coe-ice`. Policies are loaded serially. C0/local teacher assets and existing environments are reused; no downloads or uploads.

The user cap is5allocated GPU-hours, including setup/errors. The initial conservative120-full-horizon estimate was3.46hours excluding setup. First-case cold-start timing triggered an internal4.5-hour review line by1.44seconds while remaining below5hours. `evidence/budget_after_fixed_smoke.json` records the timing-only review and a submission-order mistake: a continuation submission proceeded despite that conservative-check assertion, then a temporary hold/release was recorded. No success fields were used for the decision; cases/conditions/budget remain unchanged. Actual cost is taken fromSlurm, not the conservative projection or requested time.

**Auxiliary capture correction:** the S-VAM smoke tensor was overwritten on resume because the capture flag resets and the filename repeats. The late `smoke_evidence` copy is actually a duplicate of task01_clean, not the original task00 tensor. CPU matching detected this. Original smoke per-case statistics, actions, states and videos are intact; all v3/v4 evidence is intact. The initial CPU check had two unique payloads; the original control tensor was archived before infrastructure resume, and the final hash-deduplicated count is in evidence/precision_CPU_reproduction.json; complete fusion statistics use all40 native per-case JSON records. `evidence/capture_restart_fix_plan.md` and `reproduce_capture_restart.py` preserve the actual-constructor minimal reproduction, affected scope and future fix. Locked policy source is not changed, and no valid rollout is repeated to repair an auxiliary file.

Resource errors are distinct from valid520-step failures. Completed failures are retained. Resume requires identical plan/source/checkpoint contracts; incomplete attempts and status snapshots are archived. No new run should overwrite v3/v4 evidence or repeat valid trials to improve success.

## Rebuild CPU reports from existing completed evidence

```bash
cd /path/to/Conv_AI
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 phase1/envs/models/bin/python -m alignment.v5.cpu_facts
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLCONFIGDIR=/tmp/researcher_v5_matplotlib XDG_CACHE_HOME=/tmp/researcher_v5_cache python3 -m alignment.v5.learning
# Refuses completion unless all120 trials really exist:
OMP_NUM_THREADS=4 MPLCONFIGDIR=/tmp/researcher_v5_matplotlib XDG_CACHE_HOME=/tmp/researcher_v5_cache phase1/envs/models/bin/python -m alignment.v5.analyze_closedloop
OMP_NUM_THREADS=4 phase1/envs/models/bin/python -m alignment.v5.video_examples
python3 -m alignment.v5.report
python3 -m alignment.v5.status
```

These commands do not schedule jobs or train. `cpu_facts` reads existing targets/checkpoints and performs tensor arithmetic only, with no model forward. GPU checkpoint supplementation was unnecessary for the core learning curves. Missing per-camera/current-time prediction curves and validation video losses remain unavailable. Existing v4 endpoints are not fabricated into intermediate learning curves.

V3 retains its original historical formal status. All subsequent use is exposed/exploratory, and v5 results remain a separate20-case/one-seed development experiment. Human annotation count iszero. An intervention can change input distribution, even when RMS matched; the structure control helps but cannot fully remove that alternative explanation.

## Completed result

All 120 valid trials are complete. Clean success is 10/10 for each model and condition. S-VAM OOD success is native 5/10, repeat-predicted-current 6/10, reverse-future-time 7/10; the structure control is 6/10, 5/10, 6/10. These are exploratory old-development counts, not an extension of the formal table. Read the paired cases and the simultaneous-reversal identifiability limit before drawing a mechanism conclusion.

Total v5 allocation is 1.3039 H100 GPU-hours, including a renderer-start failure and its recovery. All valid clean trials from that failed allocation were retained; the startup attempt executed zero policy commands and was not scored as a policy failure. Job 6655533 completed the remaining control OOD trials without repeating valid episodes. No new training or final-test rerun was performed.
