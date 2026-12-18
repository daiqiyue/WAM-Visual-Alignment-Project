# v10 current status: COMPLETED, no incremental OOD gain over H8

Full2000 training,40/40 valid development trials,80/80 paired starts, all reset/cache/RNG/action and93-source checks completed. Clean10/10,OOD16/30,light8/10,background4/10,sensor4/10. All30 OOD labels equalH8; only clean_case009 recovered. Relative no-alignment, only plus_case005 sensor gain.14 real520 failures,0 infrastructure errors,0 outcome-improving reruns. Actual602+2588+1695=4885GPU-sec/1.3569h. Final CPU48seconds and success plot17seconds completed.

Entry: completed_findings.md; all videos evaluation/control_gallery.html, data/paired rows and final figures under evaluation. Original checkpoints, raw points and partial snapshots retained. Global goal NOT achieved; no unchanged continuation/formal3seed/reserved140 evaluation. Next independent hypothesis: frozen clean Theia targets supervising augmented-student H17 with the exact existingv8 matched augmentation recipe; sameC0/teacher/source/expert/LR/weight. Raw-state schema audit remains a separate candidate with no frame join/render yet.

Earlier snapshots:

# v10 current status

- GPU smoke6866335: COMPLETED/0:0,602 allocated H100 seconds. H8 replay16 and independent H17 smoke16 completed; original-C0 action/memory parity, actual teacher/video gradients and masked-future check, exact parameter/all-loss restoration and inference repeat passed.
- H8 replay: all16 sample/action/alignment/video/gradient-norm fields exactly match the saved v7 prefix; action initialization digest matches the old v7 reference.
- Actual alignment gradient: H8 reaches video LoRA blocks0–8; H17 reaches0–17 in the initial fixed-window teacher-only probe. The action-feature dictionary and memory are unchanged by target replacement. This proves routing, not improved control.
- Full2000 H17 pilot6866481: RUNNING verified on compute-node, independently from original C0. Does not load smoke weights. Committed updates must be read from its own status/log;2000 endpoint not complete yet.
- CPU completion/evaluation gate6866515: queued afterany6866481; submits no GPU evaluation unless training terminal/status, all retained parameters, exact restore/inference and source hashes pass.
- New40-case clean/OOD evaluation: not submitted/not run. No new H17 success rate.
- Three-seed formal / reserved140-case evaluation: not run.

Plan: evidence/smoke_plan.json; actual cost/correctness admission: evidence/pilot_admission.json. Main evidence report: smoke_findings.md. New checkpoints/action assets route to team storage; code/logs remain personal. Original v3–v9 models/results/protocols stay unchanged. C0 sawlibero_all; posttraining onlyLIBERO-10.

Measured update medians: H8 1.0117s, H17 1.0235s. Conservative full-training estimate3877.9 allocation seconds includes observed staging/import/cleanup and margin;40-trial evaluation estimate2945.3s. Limits: smoke900, training7200, evaluation3600 GPU seconds; smoke actual602 + maximum remaining10800 =11402, below18000 cohort cap. Earlier costs are separate and retained.

These estimates are not completed GPU costs, and smoke validation losses are not a robustness result. Unchanged Theia-H8/S-VAM long training remains on hold.

Actual running snapshot: full training reached at least290 committed updates and saved latest.pt directly to shared checkpoints. Initial20-window action validation exactly equals originalv7 C0, full first16 replay equals H17 smoke, and all10 training task groups are represented. Evidence: evidence/full_prefix_replay.json. No new rollout success rate.

Measured1000 update: H17 validation actionFM0.0018635702, Theia1-cos0.62607813; same20 windows/10episodes as references. Action mean -1.97% vs no-alignment, -2.02% vsH8; only5/10 episode means improve vsH8. Not a control result. Full training still RUNNING, last verified at least1230 updates. CPU pipeline preflights6866658/8s,6866740/12s and measured-curve6866862/5s completed. Independent evidence/plot snapshots preserved. Entry paired1000_findings.md.

Current milestone: full2000 training6866481 COMPLETED2588GPU-seconds/0:0; exact all-parameter/all-loss resume and native inference passed. CPU gate6866515 COMPLETED85CPU-seconds. Fixed40 evaluation6867130 RUNNING under93-source plan; CPU summary6867131 and plot6867159 are dependency-queued. No complete new success rate. Final teacher1-cos0.523411, actionFM0.00194460; action loss regressed from1000 and is0.37% higher than no-alignment,0.33% lower thanH8. All2000 sample orders equal both references. New entry training2000_findings.md.

Live evaluator snapshot:6867130 loaded locked2k model successfully and completed at least4/40 trials; no infrastructure error in status. All93 source hashes still match. Complete success rate and independent80-start comparison remain pending; do not interpret a partial clean-only prefix as full performance.

Clean milestone: newH17 clean10/10, matching baseline10/10 and recovering oldH8 clean_case009 (H8 9/10). CPU6867319 completed1second, all20 clean starts/inputs and10 reset/cache/RNG/action records verified. OOD remains incomplete; fixed40 evaluator unchanged. Entry clean_completed_findings.md. Independent CPU data_audit inspected only898596bytes of one official raw HDF5 schema and found47D sim states/model XML; no frame join or replay yet, no newGPU experiment.
