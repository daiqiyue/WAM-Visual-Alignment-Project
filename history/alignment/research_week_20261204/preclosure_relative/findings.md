# Gripper-relative readiness stopped at clean validation

CPU job 7613699 finished in 67 seconds. The comparison used the same clean split as scheduled reobservation and matched each observation to a different clean demonstration. There were matched measurements for 307/308 training and 69/70 held-out episodes. The validation episodes covered all ten tasks. The cutoff was fitted on the training episodes using the 97th percentile of episode-maximum discrepancy. [Locked protocol](protocol.md) · [Clean fit and individual measurements](calibrated.json)

| Gripper-relative measurement | Held-out mean absolute XY distance error | Validation alerts |
|---|---:|---:|
| First-frame target and live proprioception | 0.568 cm | 1/70 |
| Original spatial head and live proprioception | 1.447 cm | 0/70 |
| Stage-aligned spatial head and live proprioception | 0.710 cm | 1/70 |

The stage-aligned head reduced error relative to the original head reading the same pre-closure frame. Its error was 25.0% higher than the tracking-only estimate. The locked advance criterion required a reduction of at least 5% relative to tracking. This gripper-relative rule did not qualify for closed-loop testing. No LIBERO-Plus observation was used in fitting or selection, and this rule issued no policy commands.
