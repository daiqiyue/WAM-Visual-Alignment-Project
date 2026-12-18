# Two-view agreement on independently reserved camera perturbations

All 240 closed-loop trajectories passed independent verification at 60 fixed LIBERO-10/Long starts across ten tasks. The panel includes 20 clean starts and two camera variants of each start. Initial physics, proprioception, and instruction matched within each clean-to-viewpoint pair. All 40 variants changed the external camera settings and external RGB bytes and retained byte-identical initial wrist RGB. The variants were absent from the recorded local exposure sources used during reservation. [Physical pairs and role decisions](matched_viewpoints.json) · [Live RGB and camera-setting hashes](camera_modality_readback.json) · [Locked protocol](../closedloop_protocol.md)

| Policy | Clean | Camera viewpoint | Clean-to-viewpoint gap |
|---|---:|---:|---:|
| Native v184 | 19/20 (95.0%) | 19/40 (47.5%) | 47.5 points |
| Fixed DINOv2 retrieval | 19/20 (95.0%) | 23/40 (57.5%) | 37.5 points |
| Appearance router | 20/20 (100.0%) | 23/40 (57.5%) | 42.5 points |
| Two-view agreement gate | 20/20 (100.0%) | 24/40 (60.0%) | 40.0 points |

The frozen geometry gate changed five viewpoint decisions and zero clean decisions. One change turned a failure into a success, none turned a success into a failure, and four left task completion unchanged. The gate improved over the appearance router by 2.5 percentage points, with a descriptive 95% task-cluster interval of 0.0 to 7.5 points. The gain over native v184 was 12.5 points, with an interval of −7.5 to 35.0 points. Eight of 20 clean starts remained successful under both variants with the geometry gate, compared with seven for the original router. [Per-case scores](paired.csv) · [Paired comparisons](report.json)

The two fixed actors both succeeded on 13 viewpoint cases, native alone succeeded on six, and retrieval alone succeeded on ten. Both failed on 11. An outcome-informed selector between these actors would therefore reach 29/40 on this panel. The original router chose retrieval for all viewpoint cases. For this subset, approaching clean performance requires an actor that can solve some of the cases where both existing actors fail. The unchanged wrist observations motivate a wrist-conditioned scene readout for the retrieval controller and a clean comparison against the existing two-view readout. [Actor choices and matched outcomes](matched_viewpoints.json)

The direct comparison used 5,570 allocated H100-seconds including 242 seconds for two failed infrastructure allocations. Reset qualification and the earlier first-frame development probe have separate receipts. The case-specific agreement threshold used original clean LIBERO-10 training images. The fixed v184 checkpoint inherits pretraining on `libero_all`. These scores cover the viewpoint family of the Long subset and one fixed training instance. [Allocation records](../camera_closedloop_allocations.psv) · [Qualification and earlier developments](../findings.md)
