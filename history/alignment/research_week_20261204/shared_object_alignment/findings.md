# Clean screen for shared object appearance weights

CPU 7608660 fit the same planar location objective with per-task and same-asset filters to the existing original clean early and partial-completion frames. The five shared assets were alphabet soup, cream cheese, moka pot, porcelain mug and white/yellow mug. Task-specific grid, location prior, representation and regularizer were identical. All fits used original clean training episodes. Validation was episode-disjoint and used original observations. [Protocol](protocol.md) · [Fit receipt and per-scope metrics](CPU_7608660/verified.json)

| Original clean validation scope | Frozen initial anchor | Per-task weights | Shared weights |
| --- | ---: | ---: | ---: |
| 97 shared target observations in 56 episodes | 1.744 cm | 1.802 cm | 1.908 cm |
| 154 total observations in 70 episodes | 1.439 cm | 1.531 cm | 1.628 cm |
| 31 partial-completion shared targets | 3.373 cm | 3.104 cm | 3.392 cm |

Sharing increased mean error on eligible targets by **0.106 cm**, with a descriptive task interval of −0.039 to +0.268 cm. The share within 2 cm on eligible observations rose from 92.9% to 94.6% under episode weighting. The prespecified promotion rule required an improvement in mean error and tolerance on the whole validation split. Neither criterion passed. This setting stayed offline, with no additional training data, first-frame evaluation or Plus policy scoring. [Per-target evidence](CPU_7608660/validation.json)

The fitted weights, validation rows and fit lock were verified and archived by job 7608782. [Course storage receipt](shared_receipt.json)
