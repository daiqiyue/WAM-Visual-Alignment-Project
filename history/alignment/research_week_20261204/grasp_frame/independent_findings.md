# Independent Long evaluation of local grasp correction

All 480 trajectories passed the locked receipt checks. We compared native v184, its DINOv2 scene-aligned router, and that router with a proprioceptive near-grasp translation. The official Long subset contains 160 cases from ten tasks, with two cases per task and condition. The 40 distinct raw physics states had not been scored in earlier panels. Twenty-three cases reused a recorded perturbation name with a fresh start. The local correction was selected on an exposed, failure-enriched development set. All fitting used the original clean LIBERO-10 training split, with a separate clean split for validation. The new data supplied evaluation only. [Protocol](independent_protocol.md) · [Frozen cases](fresh_reservation.json) · [Physics verification](fresh_headless_CPU_7603520/verified.json)

| Condition | Native v184 | DINOv2 scene router | Router with local correction |
| --- | ---: | ---: | ---: |
| Clean | 20/20 (100.0%) | 20/20 (100.0%) | 19/20 (95.0%) |
| Background texture | 2/20 (10.0%) | 16/20 (80.0%) | 12/20 (60.0%) |
| Camera viewpoint | 6/20 (30.0%) | 10/20 (50.0%) | 10/20 (50.0%) |
| Language instructions | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) |
| Lighting | 15/20 (75.0%) | 14/20 (70.0%) | 11/20 (55.0%) |
| Object layout | 19/20 (95.0%) | 18/20 (90.0%) | 16/20 (80.0%) |
| Robot initial state | 15/20 (75.0%) | 15/20 (75.0%) | 13/20 (65.0%) |
| Sensor noise | 14/20 (70.0%) | 15/20 (75.0%) | 12/20 (60.0%) |
| OOD across seven categories | 91/140 (65.0%) | 108/140 (77.1%) | 94/140 (67.1%) |
| OOD across six visual and physical categories | 71/120 (59.2%) | 88/120 (73.3%) | 74/120 (61.7%) |

The local correction rescued six OOD cases and lost twenty against the matched scene router. The net difference was −10.0 percentage points, with a descriptive 95% task-cluster interval of −19.3 to −1.4 points. It changed executed packets on 101/140 OOD cases and 8/20 clean cases. The largest net loss was on background texture, where one case was rescued and five were lost. The correction improved OOD by 2.1 points over native and left a 27.9-point gap to clean. It met the clean-loss criterion and missed the two prespecified OOD targets. The development improvement on known failures failed to generalize to the balanced independent cases. [Matched decisions](independent_paired.csv) · [Verified measurements](independent_verified.json)

The original scene router gained 32 cases and lost 15 versus native, a net gain of 12.1 points with a descriptive 95% task-cluster interval of 0.0 to 23.6 points. Clean held at 20/20. The clean–OOD gap was 22.9 points. Background texture showed the largest gain, and viewpoint success remained 50.0%, matching the rate on the earlier 320-case panel. These are separate evaluations with one training order each. Keep the scene router as the main policy. Retire the fixed near-grasp translation as a general fallback. [Earlier independent panel](../paper_evidence/broad_panel_evidence/findings.md)

Ten successful H100 allocations consumed 18,799 seconds, and four pre-action rendering failures consumed another 1,093 seconds. All 18 pre-action failures produced zero scores and were retained in their original logs. The completed pool has 111, 128, and 113 simulator successes and 49, 32, and 47 step-limit failures for native, router, and the correction respectively. The recovered task shards used the same scenario and policy locks. [GPU accounting](independent_gpu_accounting.tsv) · [Scheduler history](jobs.tsv)

The team archive verified 4,485 files, including all policy receipts, the executed actions, and the scoring lock. The readback measured 399.315 GB in use after publication. [Archive receipt](independent_shared_receipt.json)
