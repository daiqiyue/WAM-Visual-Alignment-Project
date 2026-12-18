# Acquisition timing and direct control

A clean-only detector recognizes first bilateral target contact followed by motion. The anchor is v184, the donor is v119. Both use the native 784-token interface. The 40 cases share physical starts and random seed rules and come from exposed development data.

| Development category | Native | 24 steps | Learned release | Until trial end |
|---|---:|---:|---:|---:|
| Clean | 10/10 | 10/10 | 10/10 | 10/10 |
| Light Conditions | 9/10 | 8/10 | 8/10 | 8/10 |
| Background Textures | 4/10 | 5/10 | 4/10 | 5/10 |
| Sensor Noise | 5/10 | 4/10 | 4/10 | 4/10 |
| OOD | 18/30 | 17/30 | 16/30 | 17/30 |

## What the detector measured

On 70 clean validation demonstrations with a verified acquisition, the learned detector issued 70 on-time and 0 premature declarations. Fixed-24 issued 22 on-time and 48 premature declarations. The validation scope excludes one episode without an eligible event.

On the 40 archived native background trials, the following table distinguishes early declarations on later-acquired targets from declarations when the target was never acquired. Empty declarations can overlap either group.

| Release rule | On time | Early | Late | No call | Called on never-acquired | Empty false calls |
|---|---:|---:|---:|---:|---:|---:|
| calibrated_clock | 4 | 3 | 10 | 0 | 23/23 | 1 |
| fixed24 | 8 | 9 | 0 | 0 | 23/23 | 0 |
| observed | 16 | 0 | 0 | 23 | 1/23 | 1 |

## Direct paired OOD outcomes

- Learned release versus native: 1 gained, 3 lost, 26 tied.
- Learned release versus fixed24: 0 gained, 1 lost, 29 tied.
- Learned release versus until_end: 2 gained, 3 lost, 25 tied.

The physical replay measures the native trajectories. Switching the policy changes subsequent observations. No hidden-state target labels or paired clean rendering enter the deployed policy. A learned detector in this setup recognizes motion compatible with acquisition and has no direct visual evidence of object identity.

[Per-case outcomes](cases.csv) · [Bitwise common-prefix checks](prefixes.csv) · [Frozen scope](../protocol.md)
