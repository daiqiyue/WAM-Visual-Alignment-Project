# Frozen native continuation on exposed development cases

All 56 fixed exposed cases remain in the main denominator. Six cases without a verified common handoff retain their original outcome in each arm. The four comparisons use a frozen DiT4DiT policy and the same maximum 520-command budget. The live-receiver and training-prior correction prefixes both use the simulated held mug position. Live receiver position is also simulator truth. This scope isolates the switch and continuation, without establishing a deployable visual localization effect.

| Condition | OOD compound success | Clean compound success | OOD first placement | OOD second placement |
| --- | ---: | ---: | ---: | ---: |
| Live receiver, Archived suffix | 19/48 | 7/8 | 35/42 | 20/42 |
| Live receiver, Immediate replan | 23/48 | 7/8 | 32/42 | 25/42 |
| Training prior, Immediate replan | 18/48 | 7/8 | 26/42 | 22/42 |
| Original prefix, Immediate replan | 20/48 | 8/8 | 25/42 | 25/42 |

The last two columns use the OOD cases with valid directly observed placements. The 48 OOD cases cover two tasks and 16 raw physical starts under six visual or physical perturbation categories. Clustered intervals retain the different perturbations of each sampled raw start together. They are conditional on this exposed task set. The action changes after the switch can make the paired simulator trajectories diverge.

## Immediate replan from the current receiver prefix

- Versus live receiver, archived suffix, 6 gains, 2 losses (+8.33 pp, paired descriptive interval [-4.17, +18.75]).
- Versus training prior, immediate replan, 5 gains, 0 losses (+10.42 pp, paired descriptive interval [+4.17, +18.75]).
- Versus original prefix, immediate replan, 3 gains, 0 losses (+6.25 pp, paired descriptive interval [+2.08, +8.33]).

Among primary cases with a verified stable first mug at the common live-receiver handoff:

- live_delayed retained the first mug in 32/32 cases, with 17 compound successes.
- live_immediate retained the first mug in 32/32 cases, with 23 compound successes.

## Perturbations

| Development category | Live receiver, suffix | Live receiver, replan | Training prior, replan | Original prefix, replan |
| --- | ---: | ---: | ---: | ---: |
| Background Textures | 0/8 | 0/8 | 0/8 | 0/8 |
| Camera Viewpoints | 1/8 | 2/8 | 1/8 | 1/8 |
| Light Conditions | 4/8 | 6/8 | 5/8 | 5/8 |
| Objects Layout | 8/8 | 8/8 | 8/8 | 8/8 |
| Robot Initial States | 4/8 | 5/8 | 3/8 | 4/8 |
| Sensor Noise | 2/8 | 2/8 | 1/8 | 2/8 |

Per-case data and arithmetic are in [verified.csv](verified.csv) and [verified.json](verified.json). A repeated shadow packet at a recovery handoff adds zero physical commands. Original persisted rollout action hashes remain in their source folders. The report reruns no policy.

Final result fingerprint `877b2a5800f3a05db36fe86de09b98ec839f290270188d0e6962fbed724c6cec`.
