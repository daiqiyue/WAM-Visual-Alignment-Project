# v6 live status

Updated UTC: 2026-11-07T11:27:51.897173+00:00

Storage: completed and audited;73,343 files /124.01GiB relocated.
All21 original formal checkpoint hashes and13 historical content fingerprints match.
Personal project was14GiB after migration; environments, code and private recovery backups stay personal.
All new v6 checkpoint saves go directly into the team shared checkpoint root.

CPU:4 routing/gradient/mapping/restore tests passed; actual native-head parity0;
Theia198 encoder keys loaded strictly without executing custom remote code.

## Actual GPU runs

| Label / method | State | Committed updates | Restore verified |
|---|---|---:|---|
| adequacy5000_attempt0 / multilayer_baseline | completed | 5000/5000 | True |
| fit512_attempt0 / multilayer_baseline | completed | 512/512 | True |
| full_data500_attempt0 / agra_dinov2 | completed | 500/500 | True |
| full_data500_attempt0 / agra_theia | completed | 500/500 | True |
| full_data500_attempt0 / multilayer_baseline | completed | 500/500 | True |
| smoke64_attempt0 / agra_dinov2 | completed | 64/64 | True |
| smoke64_attempt0 / agra_theia | completed | 64/64 | True |
| smoke64_attempt0 / multilayer_baseline | completed | 64/64 | True |
| smoke64_attempt0 / multilayer_frozen | completed | 64/64 | True |
| smoke64_attempt0 / singlelayer_baseline | completed | 64/64 | True |
| smoke64_attempt0 / svam | completed | 64/64 | True |
| smoke64_attempt0 / svam_structure_control | completed | 64/64 | True |

Capacity / pilot gate: COMPLETED.
Running/queued is not completed. A four-window fitting gate is not convergence.
New clean/OOD development evaluation: completed, 24/24 valid,4/10 tasks. No general robustness benefit is claimed.
The pilot, if admitted, starts each arm independently from the same C0 video/fresh head.
Initial completed training+24 control allocations:6011GPU-seconds (3990+2021), below initial2GPU-hours.
Separate baseline500→5000 adequacy stage: training max8100GPU-seconds plus conditional fixed4 clean trials max1500GPU-seconds.
Adequacy jobs: {"training_job": "6843048", "training_status": "submitted; not completed", "created_UTC": "2026-11-06T14:30:59.059301+00:00", "training_max_GPU_seconds": 8100, "conditional_control_max_GPU_seconds": 1500, "plan": "evidence/adequacy_plan.json", "training_finalizer_job": "6843049", "control_job": "6845044", "control_finalizer_job": "6845045"}
Adequacy decision: No teacher/S-VAM expansion is automatic; assess the fixed baseline adequacy evidence first.

Evidence: storage_report.md, report.md, pilot_results.csv, evidence/progress.json.
Historical v3/v4/v5 models, results and protocols retain their original contents.
