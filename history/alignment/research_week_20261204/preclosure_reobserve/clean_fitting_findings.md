# Pre-closure DINOv2 alignment on original clean demonstrations

All ten task-level GPU extractions and fit 7613211 completed. The 485 training observations come from all 308 original clean demonstrations. The independent set has 110 observations from 69 clean demonstrations, plus one original demonstration with no eligible open-gripper checkpoint. That demonstration counts as a timetable abstention. All ten tasks are represented and no physical-frame mismatch remains. The learned readout is a spatial head over frozen dual-camera DINOv2 patches.

| Target position estimate | Mean planar error per held-out episode | Training-derived takeover cutoff | Held-out episodes with an alert |
| --- | ---: | ---: | ---: |
| First observation carried forward | 0.568 cm | — | — |
| Current observation with the original head | 1.437 cm | 4.163 cm | 2/70 |
| Current observation with pre-closure alignment | 0.717 cm | 1.897 cm | 0/70 |

Pre-closure alignment reduced error by 50.1% relative to the original head at the same current frame. The first observation still gave the lowest error on clean demonstrations. In the held-out measurements only one of 110 clean target positions moved horizontally by more than 1 cm relative to the initial frame. The current vision heads therefore qualify for the development control comparison, where the initial scene estimate can be less reliable. The table measures representation error and a prospective decision on original demonstrations. Task completion under either decision rule is measured by the actual closed-loop jobs.

[Audited clean metrics and episode-level rows](clean_fit_verified.json) · [Frozen samples](clean_lock.json) · [Timing audit](timing_review.json) · [Execution record](jobs.tsv)
