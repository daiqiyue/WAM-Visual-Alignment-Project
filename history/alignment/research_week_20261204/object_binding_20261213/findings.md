# Original-clean object location supervision, December 13

Two matched experiments completed on PACE. Both used 659 original clean LIBERO-10 target observations from 308 training demonstrations and evaluated 151 original observations from 69 disjoint validation demonstrations. All hypotheses used the same frozen dual-view DINOv2 features, location head capacity, wide 3D deployment lattice and decoder. No new policy scores or LIBERO-Plus training inputs were produced. The reserved cases were untouched.

## Learn to reject a different object in the same image

Slurm 7732380 completed in 91 allocated CPU seconds. Auxiliary paired supervision used 296 training role/frame pairs across six tasks. The comparison required the actual alternate object and a matched point away from both labeled objects to be equally visible at the same radius. The clean validation contains 67 eligible target-role pairs across 39 independent episodes.

| Training arm | Correct forced choices | Prediction nearer alternative object | Full-scene mean XY error |
| --- | ---: | ---: | ---: |
| Spatial likelihood | 67/67 | 0/67 | 1.013 cm |
| Same-radius background contrast | 67/67 | 0/67 | 1.011 cm |
| Real same-image object contrast | 67/67 | 0/67 | 1.035 cm |

The original readout reproducibly reached the ceiling using appearance without its explicit position prior. The independently computed prior alone reached 98.7% episode-weighted accuracy. Only one candidate pair had ambiguous prior odds and only that same pair favored the other object. All three readouts correctly distinguished it. This slice cannot establish a benefit of explicit hard negatives. The independent verification matched all 151 original location-control predictions within 0.00001 cm. The same-image candidate missed its predefined clean gate. [Protocol](protocol.md) · [Paired results](verified.json) · [Independent verification](independent.json)

## Isolate centimeter-scale discrimination

Slurm 7732429 completed in 108 allocated CPU seconds. Both auxiliary conditions used all 659 original observations. They compared a true center with a point along the identical horizontal direction at 4 cm or 1.5 cm. Numbers below are episode-weighted. The local margin count includes all 1,125 actual visible direction probes on the held-out frames and is a probe count, with multiple probes per observation.

| Training arm | Mean XY error | Within 1 cm | Within 2 cm | Correct 1.5 cm probe margins |
| --- | ---: | ---: | ---: | ---: |
| Spatial likelihood | 1.013 cm | 64.49% | 88.89% | 859/1,125 |
| 4 cm contrast | 0.964 cm | 65.22% | 88.16% | 863/1,125 |
| 1.5 cm contrast | 0.984 cm | 62.56% | 88.41% | 880/1,125 |

The 1.5 cm auxiliary loss improved the tested local ranking but reduced full-scene 1 cm coverage by 1.93 percentage points relative to spatial likelihood. Its 2 cm gain relative to spatial likelihood was −0.48 points, with a descriptive task-resampled interval of −2.60 to +2.22 points. Relative to the 4 cm contrast, the gain was +0.24 points with an interval of −1.75 to +2.78 points. On the 15 naturally moved observations, mean error was 1.426, 1.180 and 1.339 cm respectively. Fine rank therefore did not translate to reliable accuracy under the original unrestricted decoder. The tight contrast missed the frozen 2 cm and 1 cm gates. The 4 cm condition is a comparison arm. Its slightly lower mean was not used to select a candidate after validation. [Protocol](precision_protocol.md) · [Paired results](precision_verified.json) · [Independent metrics](precision_independent.json) · [Publication figure](localization_precision.pdf)

## Consequence for the research claim

Both experiments alter the auxiliary supervision while keeping the inference contract fixed. The first shows an evaluation ceiling. The second shows that success on local score pairs is insufficient to improve final unrestricted precision. Neither produces a new closed-loop OOD claim. A useful subsequent comparison needs states where the fixed readout is actually decision-limited, e.g. target–receiver alignment at a verified action deadline, followed by matched execution that tests contact and stable placement. A proposal should keep calibrated location support, action timing, and the action module fixed while isolating the new signal. [Experiment protocol and evidence schedule](paper_protocol.md)
