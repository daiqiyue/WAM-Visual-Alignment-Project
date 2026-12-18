# Effect of perturbation coverage on the completed Long comparison

The appearance router gained 22 net OOD successes over native v184 in the 120-case official Long subset. Background texture accounted for 14 of those 22 net successes. Removing that category leaves an 8.0-point gain across the other five categories, with a descriptive task-cluster interval of −5.0 to 22.0 points. The router's clean-to-OOD gap rises from 10.8 to 12.0 points in that comparison. [Verified case table](expanded_results/paired_cases.csv) · [Complete sensitivity output](official_perturbation_sensitivity.json)

| Perturbations included | Native v184 | Fixed DINOv2 retrieval | Router | Router gain vs native, pp | Router clean-to-OOD gap, pp |
|---|---:|---:|---:|---:|---:|
| All six categories | 73/120 | 93/120 | 95/120 | +18.3 | 10.8 |
| Appearance and sensing | 45/80 | 65/80 | 65/80 | +25.0 | 8.8 |
| Object layout and initial robot state | 28/40 | 28/40 | 30/40 | +5.0 | 15.0 |
| All except background texture | 70/100 | 76/100 | 78/100 | +8.0 | 12.0 |
| All except camera viewpoint | 58/100 | 80/100 | 82/100 | +24.0 | 8.0 |
| All except lighting | 58/100 | 75/100 | 77/100 | +19.0 | 13.0 |
| All except object layout | 57/100 | 80/100 | 80/100 | +23.0 | 10.0 |
| All except initial robot state | 61/100 | 78/100 | 80/100 | +19.0 | 10.0 |
| All except sensor noise | 61/100 | 76/100 | 78/100 | +17.0 | 12.0 |

For background texture, viewpoint, lighting, and sensor noise, the router selected the fixed retrieval policy in every case. The 25.0-point gain over native v184 on those four categories, with a descriptive interval of 11.3 to 38.7 points, comes from the retrieval policy on this panel. The two net successes from routing beyond fixed retrieval both come from the object-layout category. The paired gain over native for object layout and initial robot state combined was 5.0 points, with a descriptive interval of −7.5 to 15.0 points. [Actor choices and outcomes](expanded_results/paired_cases.csv)

This retrospective analysis keeps the router's 18/20 clean outcomes fixed and reuses the same ten task clusters across comparisons. It uses one training order and zero new rollouts. The groupings describe which categories drive the measured gain. The complete six-category result remains the primary comparison, with uncertainty from additional training orders evaluated separately. [Analysis source](official_perturbation_sensitivity.py) · [Primary comparison](official_140_research_readout.md)
