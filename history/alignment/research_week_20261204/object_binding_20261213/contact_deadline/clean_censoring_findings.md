# Original clean phase targets and censoring

The physical readback covers all 308 original clean training demonstrations, 82,549 saved states with registered wrist poses, and 16 placement roles. Of 493 final On/In predicates met, 361 show a terminal run of at least eight consecutive saved states with detached grippers, 55 show two to seven, six show one, and 71 end in contact. The 132 shorter observations limit what a persistence target can learn about the interval after a recording ends. The pudding and book in caddy tasks illustrate task dependence. Twenty-seven of 29 successful pudding examples and all 33 successful examples for the book end with contact.

Each original decision window now has separate fields for current attainment, current finger contact, and observed persistence at 2, 8 and 24 registered states. Persistence is defined only at currently detached placements. An observed violation counts as a loss. A fully observed span with no violation counts as retained. The remaining at-risk labels are unknown. Original RGB index t maps to original physical state t+1, and episode weights sum to one before subsetting. The labels use no synthetic images or evaluation perturbations. [Physical audit](clean_phase_panel_findings.md) · [Label receipt](clean_phase_supervision_receipt.json)

| Scope | Count |
| --- | ---: |
| Registered frame-role labels, training only | 17,135 |
| At-risk rows at decision time | 4,252 |
| 24-state span retained, observed loss, unresolved tail | 3,329 / 41 / 882 |
| Rows scored in common five-fold held-episode analysis | 3,370 |
| Distinct episodes in scored slice | 243 |

The following CPU probes use the current pose and gripper, goal role, task and elapsed time. They omit the receiver pose and any later observation. They compare the same episode folds on the same observable labels. They measure the bias induced by hypothetical label handling. They do not estimate the outcome of an unobserved tail or use a visual encoder.

| Label-handling model | Brier ↓ | Log loss ↓ | Average precision for 41 observed losses ↑ | Predicted retain rate on actual observed losses ↓ |
| --- | ---: | ---: | ---: | ---: |
| Treat every unresolved tail as a loss | 0.04255 | 0.17762 | 0.47524 | 0.40043 |
| Mask unresolved tails in a fixed-horizon loss | 0.01218 | 0.05261 | 0.33385 | 0.90887 |
| Discrete-time hazard fitted over observed time | 0.01382 | 0.07239 | 0.10998 | 0.98421 |

The held-episode interval for the Brier change of masking relative to treating the tails as losses is [−0.03956, −0.01993]. Masking substantially reduces mean underprediction of persistence. It also reduces ranking performance on the small observed failure class. With these features and regularization, the time-to-loss model has still poorer ranking and slightly worse calibration than the fixed-horizon mask. This was one fixed probe. A rare-event predictor with different inputs may behave differently. There are no new trained-policy scores. [Fixed-horizon evidence](clean_censoring_probe_verified.json) · [Time-to-loss evidence](clean_survival_probe_verified.json)

The next visual test must score present attainment and detachment separately before using a persistence predictor to decide a replan. It needs an independent original clean validation split and a matched role, progress and proprioception control. The clean label coverage and the frozen-policy handoff experiment address different questions and cannot establish a learned visual controller’s OOD gain.
