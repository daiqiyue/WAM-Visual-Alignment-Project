# Clean-only transfer to six official LIBERO-Plus Long perturbation types

The frozen appearance router completed 95/120 perturbed episodes (79.2%) and 18/20 clean episodes (90.0%). The native v184 policy completed 73/120 perturbed episodes (60.8%) and 18/20 clean episodes. Relative to native v184, the router gained 36 matched OOD cases and lost 14, for a net gain of 18.3 percentage points. The descriptive 95% task-cluster interval was 6.7 to 29.2 points. The router's own clean-to-OOD gap was 10.8 points, with a descriptive interval of −15.0 to 30.0 points. This misses the predeclared point criterion of a gap no greater than 10 points. [Full outcome table](expanded_results/findings.md) · [Per-case data](expanded_results/paired_cases.csv) · [Figure](official_140_success_and_headroom.pdf)

| Condition | Native v184 | Fixed DINOv2 retrieval | Appearance router |
|---|---:|---:|---:|
| Clean | 18/20 | 19/20 | 18/20 |
| Background texture | 3/20 | 17/20 | 17/20 |
| Camera viewpoint | 15/20 | 13/20 | 13/20 |
| Lighting | 15/20 | 18/20 | 18/20 |
| Object layout | 16/20 | 13/20 | 15/20 |
| Robot initial state | 12/20 | 15/20 | 15/20 |
| Sensor noise | 12/20 | 17/20 | 17/20 |
| OOD total | 73/120 | 93/120 | 95/120 |

The largest observed advantage was under background changes, where retrieval recovered 14 cases beyond native v184. Fixed retrieval solved 93/120 OOD and 19/20 clean. The appearance router gained two OOD successes in net count and lost one clean success relative to fixed retrieval. The exact blind assignment conditioned on each task, perturbation type and number of retrieval selections also averages 95/120. These data support the value of the retrieval policy and show limited additional case-specific benefit from the appearance rule on this panel. [Exact matched-budget diagnostic](official_140_conditional_routing.json)

Of the 25 OOD failures, 10 defeated both fixed actors and 15 had a successful alternate actor. Under camera viewpoint changes, the router selected retrieval in all 20 cases. Native v184 alone would have succeeded on six of the seven router failures, and one defeated both actors. Retrieval also succeeded on four viewpoint starts that native v184 failed. These retained outcomes motivate a geometry reliability check calibrated on clean observations. A deployment test needs to infer reliability from the input images and robot state without using the evaluator's perturbation label. The hindsight either-actor coverage of 110/120 describes the potential of the measured actors on these cases. [Paired failure analysis](official_140_conditional_routing.json)

The seven H100 scoring allocations used 16,706 GPU-seconds (4.64 H100 hours). An independent CPU readback verified all 420 trajectories, including the common physical and observation reset and identical selected-actor action traces. The 113 cases whose variant names were absent from the local exposure register gave 92/113 for the router, 90/113 for fixed retrieval, and 69/113 for native. The name-based check measures recorded local exposure. The evaluation covers the Long suite, six perturbation types, and one fixed 10,000-step training instance. It keeps the 210-start familiar-variant comparison separate. The released starting checkpoint saw `libero_all`. Post-training, the DINOv2 layout readout, and the router calibration use original clean LIBERO-10 only. Two controlled variations of the clean continuation order remain in progress. [Audit and field definitions](expanded_results/analysis.json)
