# Wrist tracking during transport

We exactly replayed 63 distinct archived action streams covering 40 paired original and relative-layout closed-loop starts. The original controller reached 57 defined carry windows. It achieved sustained bilateral acquisition and at least 2 cm motion in 56. Two windows showed a final bilateral absence starting at least four steps before commanded opening, with at least 1 cm downward motion. The relative-layout variant had seven sustained bilateral losses and three corresponding downward-motion cases. These counts describe monitored windows and are correlated within episodes and across the reuse of the same physical start.

Across 340 original and 311 relative-layout eligible checkpoints after acquisition, the prospective wrist-lag threshold fired zero times. All observed losses lacked a preceding alarm. This indicates that the tested forward tracking criterion provides little coverage of the observed physical failures. A lack of bilateral contacts alone cannot distinguish sliding, rotation within the hand, or an object that remains held by one finger and another surface.

The original controller failed nine whole tasks. One failure was a monitored carry loss in the sensor tomato-sauce case. A second measured loss on the lighting mug case still ended in success. Four of the nine failures shared the porcelain-mug-on-left-plate goal and had acquired the mug without the defined prolonged pre-opening loss. The repeated failure motivates a placement-focused clean oracle.

[Per-carry event table](audit_7574150/events.csv) · [Exact replay and alarm counts](audit_7574150/verified.json)

## Causal tracking-only hold

| Clean demonstration-start policy | Whole task | Holds | Episodes changed at all |
|---|---:|---:|---:|
| Original geometry | 53/70 | 0 | 0 |
| Timed wait | 51/70 | 94 | 57 |
| Lag-triggered wait | 53/70 | 1 | 1 |

In the lag-triggered comparison 69/70 episodes reused the exact unchanged trajectory. The one modified episode had the same outcome. The timed hold recovered one failure and lost three successes. All 70 original physical command streams reproduced their archived hashes. Modified variants shared the exact executed prefix through their first inserted chunk. The lag-triggered candidate stayed below the direct-development gate.

[Clean outcomes](CPU_7574190/cases.csv) · [Verification](CPU_7574190/verified.json) · [Predeclared rule](protocol.md)
