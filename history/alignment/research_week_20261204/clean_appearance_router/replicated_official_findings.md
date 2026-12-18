# Clean-trained visual retrieval across three training orders

All 1,260 scored trajectories passed verification. The three training orders shared the initial 5,000-update checkpoint, continued on the same original clean LIBERO-10 split, and used the same 140 physical cases. Each order evaluated three policies on 20 clean cases and the same 120 LIBERO-Plus Long cases across six perturbation types. The geometry readout and retrieval library used 308 original clean demonstrations. The appearance threshold was fixed from clean data. The released base used `libero_all` before this project's post-training. [Locked comparison and uncertainty](replicated_official_panel.json) · [Training and execution status](../STATUS.json)

| Training order | Native clean | Fixed retrieval clean | Router clean | Native OOD | Fixed retrieval OOD | Router OOD | Router clean-to-OOD gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 18/20 | 19/20 | 18/20 | 73/120 | 93/120 | 95/120 | 10.8 pp |
| First replica | 19/20 | 19/20 | 19/20 | 70/120 | 94/120 | 95/120 | 15.8 pp |
| Second replica | 19/20 | 19/20 | 19/20 | 72/120 | 95/120 | 97/120 | 14.2 pp |
| Total over the three orders | 56/60 | 57/60 | 56/60 | 215/360 | 282/360 | 287/360 | 13.6 pp |

The router improved OOD success over native v184 by a mean **20.0 percentage points** across training orders, ranging from 18.3 to 20.8 points. The descriptive 95% interval that resamples the same task clusters across all three orders is **8.3 to 31.4 points**. Clean counts matched native in each order. The mean gain over fixed DINOv2 retrieval was **1.4 points**, with an interval of **−0.6 to 3.9 points**. The study supports a gain for the retrieval-based system over native v184. Evidence for a material added benefit from the appearance rule is limited. The smallest measured clean-to-OOD gap was 10.8 points, so all three orders missed the fixed 10-point gap criterion. [Paired effects by order](replicated_official_panel.json)

| Evaluation category | Native | Fixed retrieval | Appearance router |
|---|---:|---:|---:|
| Background texture | 7/60 | 52/60 | 52/60 |
| Camera viewpoint | 42/60 | 41/60 | 41/60 |
| Lighting | 46/60 | 54/60 | 54/60 |
| Object layout | 48/60 | 39/60 | 45/60 |
| Robot initial state | 37/60 | 45/60 | 44/60 |
| Sensor noise | 35/60 | 51/60 | 51/60 |

Background texture accounts for 45 of the 72 net gains over native. Removing that category in a descriptive sensitivity check leaves 235/300 versus 208/300, a 9.0-point gain. Each category's 60 results repeat 20 starts across three training orders. The uncertainty summaries pair these starts and describe the ten task clusters and trained policies. The study covers six Long categories. [Original case table](expanded_results/paired_cases.csv) · [First replica case table](replica_evaluation/order_1/expanded_results/paired_cases.csv) · [Second replica case table](replica_evaluation/order_2/expanded_results/paired_cases.csv)

The independently reserved camera comparison retained clean performance and recovered one additional viewpoint case with a geometry veto. Its remaining 40-point gap and the paired failure replays point to limits in the candidate actors as well as selection. [Camera comparison](../camera_geometry_gate/camera_closedloop_results/findings.md) · [Archived-action progress](official_failure_replay.md)
