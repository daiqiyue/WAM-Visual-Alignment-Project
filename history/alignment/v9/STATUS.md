# v9 当前状态 · 已退出研究主线

2026-11-11 按用户要求撤下针对评测扰动设计的训练路线。本版本相关策略权重已删除。v14 的光度增强对照权重作为历史参考保留。v28 和 v31 原为只读诊断，无新增策略权重。历史结果、日志、录像和冻结源码快照保留用于审计。

[清理范围与实际执行记录](/path/to/Conv_AI/alignment/cleanup_20261111/README.md) · [当前视觉编码器对齐入口](/path/to/Conv_AI/alignment/VISUAL_ENCODER_ALIGNMENT.md)

以下保留旧状态快照。

---

# v9 COMPLETE — final verified results

Two models completed2000 updates and80/80 valid development trials. Clean9/10 each; OOD15/30 vs16/30,2OOD gains/1loss; no credible near-clean result. All40 within and80 cross-recipe starts/input checks passed;31 genuine520 failures,0infraerrors/no failure rerun. Training7363 +smoke699 +eval3527=11589GPU-seconds/3.2192h. Full report:completed_findings.md. Next independent v10 layer experiment has CPU checks only; no new GPU experiment. Earlier entries below are historical snapshots.

# v9 status

- Decision: planned one-factor augmentation-distribution comparison; DECISION.md.
- Custom CPU augmentation operators: implemented.
- Synthetic-fixture CPU invariants: completed/passed; evidence/cpu_augmentation_tests.json.
- Real training-frame generation: completedCPU6863116/52seconds,30windows/10episodes/450opticalvariants/35.6MB.
- Image review: completed10 preselected sheets across all tasks by assistant; human reviews0, no proof of control or optimal-label recoverability.
- GPU correctness/cost smoke: COMPLETED6863420/699GPU-seconds,16committed updates per arm plus five-family no-update gradient probes; exact restore and native sampling passed. CPU6863566 admission passed; estimated full training8736seconds within10800cap.
- Policy training: COMPLETED6863653,2000 each,7363GPU-seconds/0:0, exact restoration and native sampling passed. Both independently started originalC0, not smoke/control weights. Final CPU admission is running; no v9 rollout result.
- Closed-loop evaluation: RUNNING6865025,80 prelocked exposed-development trials, no completed cohort success rate. CPU summary6865026 pending after it; do not modify75 frozen sources.
- Heldout or new three-seed formal evaluation: not run.

Completed predecessor: ../v8/continuation/completed_findings.md. Goal remains
unproven; neither lower auxiliary loss nor this CPU check is a robustness result.
All v8 protocols, checkpoint hashes, outcomes and frozen sources remain unchanged.

CPU entry guard and exact v8 optimization/validation-equation AST checks passed. Actual login entry rejected before torch import.58 smoke sources and62 full-training sources frozen in the respective plans; do not edit them. Full plan29a502a170c9234f6324d57c0951f1f340c4381ff80f8ffc748d980d20edb06d. Original sampler,head,teacher definition,LR,loss weights and normalization unchanged.

Latest check UTC 2026-11-08T01:14:29.065926+00:00: CPU evaluation entry preflight6863746 passed without CUDA initialization; live-training gate correctly rejected early evaluation. CPU6863824 waits for terminal training and will submit the fixed80 only after correctness/budget checks. CPU6863842 waits to summarize actual curves. No new rollout results.

Evaluation report/CSV/HTML labels corrected from v8 to v9, with pre-correction sources/evidence preserved under evaluation/evidence/provenance_label_history. Final plots and descriptive report now require80/80 valid new trials,40/40 within-recipe pairs,80/80 cross-recipe pairs, and complete denominators. CPU preflight6863905 submitted; no extra GPU computation. Frozen62 training files reverified unchanged.

First-arm1000 validation completed: cleanFM0.00264341 (initial0.00189449), new-recipe augmentedFM0.05124060 (initial0.07334503), memoryMSE0.09005441 (initial0.09428898). Mixed offline evidence; no method comparison or control claim. Actual CPU preflight6863905 COMPLETED225seconds/0:0; all new reporting gates passed, CUDA not initialized. Partial curves6863918 submitted. Entry: control1000_findings.md.

Partial curves6863918 COMPLETED11CPU-seconds/0:0, actual snapshot1032 first-arm updates,308 episodes/1031 unique windows,2 validation points. Four PNG/PDF assets saved in team storage and visually inspected; no second-arm data or control success yet. Main training last scheduler checkRUNNING33:05.

Sensor reporting completed/CPU-checked against real old v8 records: planned development sensor families0motion/1Gaussian/3zoom/5fog/1glass per model. Zero planned coverage stays unavailable. New per-family rates remain not run; the final reporting pipeline now emits all five rows without changing any case or aggregate denominator. Entry:sensor_breakdown_protocol.md. Training6863653 last confirmedRUNNING40:11, first arm1301updates.

First arm COMPLETED2000, exact next-update parameter/loss differences0 and native8x7 sampling repeat passed. Validation cleanFM0.00245474, augmentedFM0.03971787, memoryMSE0.08536789; all improved from1000, clean still above initial. All308episodes/1987windows; full2000 data-order matches oldv8. Second arm independently initializedC0; enclosing6863653 remainsRUNNING. CPU curves6864142 submitted. Entry:control2000_findings.md. No v9 rollout yet.

CPU curves6864142 COMPLETED19seconds, actual first-arm2000 snapshot preserved separately; three true validation points and all raw training dots. Second arm actual25-update sample/augmentation prefix matches control; its first16 loss/gradient fields exactly reproduce own smoke. Enclosing6863653 remainsRUNNING, newv9 rollout count0.

Actual matched1000 validation complete: consistency vs augmentation-control cleanFM+2.5847% (lower1/10task means), augmentedFM-2.1106% (lower7/10), memoryMSE-7.1498% (lower10/10). Same20 sample identities and augmentation metadata,10 independent validation episodes, same first1000 training input prefix. No robustness/convergence or early checkpoint claim. Main6863653 remainsRUNNING toward second2000; CPU curves6864674RUNNING. Entry:paired1000_findings.md.

Matched1000 curves6864674 COMPLETED23CPU-seconds/0:0, five actual validation measurements, raw training snapshots2000control/1062method, all308train episodes in each observed prefix. Figures stored in team assets, visually inspected; saved immutable snapshot proof:evidence/paired1000_curve_snapshot.json. Main training continues toward second2000; no new v9 rollout.

Both2000 and scheduler COMPLETE6863653/7363GPU-seconds/0:0; exact restore and native sampling passed. Each308episodes/1987windows; all2000 sample/augmentation sequences match. Final cleanFM0.00245474/0.00256520, augmentedFM0.03971787/0.03928724, memoryMSE0.08536789/0.07449033; mixed offline evidence. Full curves6863842 COMPLETED19CPU-seconds. Final admission6863824RUNNING, no evaluation submitted/result yet. Entry:training_report.md. Actual v9GPU used8062sec including smoke; max after full eval13462sec<18000, previousv8 costs separate.

Final admission6863824 COMPLETED87CPU-seconds/0:0: finite checkpoint/optimizer, all62 snapshots, shared C0, exact prefixes/sampling/augmentation/coverage, restore/inference and actual budget checks passed. Evaluation6865025 verifiedRUNNING, source/allocation guard passed before torch, C0 staging26.06seconds. Plan 743b11895a181e7428c2388468f4d41ab482226297f9c36c81a113ca902c9369 freezes75 source files and both2000 checkpoints,40 cases/model; CPU summary6865026 pending. No policy success rate yet. Completed smoke+train8062GPU-seconds, ongoing evaluation final cost pending, admitted cohort max13462<18000.

Actual closed-loop execution verified: first trialaugmentation_only/clean_case000 COMPLETED success264steps/33chunks. Source contract, resetcounter/cache/RNG, finite264x7 executed actions and oldv8 identical initial physics/input passed CPU checks. Video is in team shared assets. This is startup evidence only, not a cohort or alignment success-rate conclusion. Audit:evaluation/evidence/startup_first_valid_trial.json; live valid counts:evaluation/evidence/live_progress.json. Enclosing6865025 remainsRUNNING.

Control clean subset COMPLETED9/10, identical success labels to oldv8 matched2000 augmentation control; onlyclean_case009 failed at genuine520-step limit. All10 reset/cache/RNG/action traces and oldv8 initial-state/input pairs passed CPU checks; no infraerror or policy-failure rerun. OOD control still running, consistency evaluation not started; no alignment or aggregate OOD score yet. Entry:control_clean_findings.md.

Control40/40 and CPU audit6865571 COMPLETE11seconds/0:0: clean9/10, OOD15/30 (light7/10,bg4/10,sensor4/10), oldsame-budget control9/10,17/30. One gain/three losses; no coverage benefit in this fixed development control. All40 starts/inputs and execution/source checks passed,16genuine520 failures,0infraerrors/no failure rerun. Actual80-result final-figure guard refused partial data. Consistency model still running; no alignment comparison yet. Entry:control_completed_findings.md. Partial derived snapshot preserved independently.

Both clean subsets COMPLETE9/10 each. Paired flips:consistency losesclean_case006 and gainsclean_case009; net0clean successes. All20 source/reset/cache/RNG/action checks and10within-v9 initial-state/input pairs passed. Genuine520 failures kept; no infraerror/rerun. MethodOOD still running; actual metadata counts40control/14method at last check. Entry:clean_both_findings.md, evidence:evaluation/evidence/clean_both_completion.json.
