# Independent 320-case official Long comparison

Two frozen policies executed all 640 trajectories under the same lock. The 320 cases cover 80 distinct raw physics states. Each task contributes four cases per category. Results apply to the evaluated Long subset.

| Condition | Native v184 | Scene-aligned router | Paired change | 95% descriptive interval |
| --- | ---: | ---: | ---: | ---: |
| Clean | 38/40 (95.0%) | 38/40 (95.0%) | +0.0 pp | +0.0 to +0.0 pp |
| Background texture | 6/40 (15.0%) | 28/40 (70.0%) | +55.0 pp | +42.5 to +67.5 pp |
| Camera viewpoint | 11/40 (27.5%) | 20/40 (50.0%) | +22.5 pp | +0.0 to +45.0 pp |
| Language instructions | 39/40 (97.5%) | 39/40 (97.5%) | +0.0 pp | +0.0 to +0.0 pp |
| Lighting | 31/40 (77.5%) | 33/40 (82.5%) | +5.0 pp | -15.0 to +25.0 pp |
| Object layout | 37/40 (92.5%) | 31/40 (77.5%) | -15.0 pp | -30.0 to +0.0 pp |
| Robot initial state | 24/40 (60.0%) | 27/40 (67.5%) | +7.5 pp | -2.5 to +17.5 pp |
| Sensor noise | 22/40 (55.0%) | 31/40 (77.5%) | +22.5 pp | +5.0 to +45.0 pp |
| OOD · seven categories | 170/280 (60.7%) | 209/280 (74.6%) | +13.9 pp | +6.4 to +21.1 pp |
| OOD · visual and physical | 131/240 (54.6%) | 170/240 (70.8%) | +16.2 pp | +7.5 to +24.6 pp |

## Robustness targets

- OOD · seven categories had 61 paired gains and 22 losses. The router's clean–OOD gap was 20.4 pp (+11.8 to +28.9 pp). The three preset point-estimate targets passed for 2/3 criteria. With the same weights on the earlier panel, the paired OOD gain was +15.7 pp.
- OOD · visual and physical had 61 paired gains and 22 losses. The router's clean–OOD gap was 24.2 pp (+14.6 to +33.8 pp). The three preset point-estimate targets passed for 2/3 criteria. With the same weights on the earlier panel, the paired OOD gain was +18.3 pp.

[Full conditions and task-level contrasts](verified.json) · [Success-rate figure](official_long_320.pdf)
