# Geometry-dependent donor reliability

The added interaction achieved 55/70 on the held-out clean starts, compared with 57/70 for the existing donor-prior model and 56/70 for both fixed proposal controls. Five selections changed relative to the existing donor-prior model, producing two lost successes and no new successes. Relative to nearest retrieval, it gained six and lost four, exceeding the allowed two regressions. The fixed screen therefore leaves it out of direct Plus evaluation. [Protocol](protocol.md) · [Verified outcomes and executed-action evidence](verified.json)

Training used 1,075 previously verified physical transfers from 308 original clean LIBERO-10 starts. The residual reduced its regularized fit objective from 0.50953 to 0.48913 on 325 discordant comparisons from 118 training starts. Individual donor histories were sparse, with only one or two observed transfers for 106 of the 284 observed donors. The fit objective fell while held-out task completion declined. [Weights and training sources](weights.json)

In the design actually used by the loss, only 4 of 284 donors had comparison rows spanning all seven context directions. For 112 donors the comparison rows supplied zero independent directions. Most donors therefore depend on regularization for at least one context coefficient. [Training-design audit](support_audit.json)

All clean validation scores reuse the same pool of 233 physically verified trajectories, with the archived commands and the original Cosmos weights.

The fits and validation records are archived with verified checksums in course shared storage. Team usage after this write was 399.138 GB with the active independent-evaluation reserve still available. [Shared archive receipt](shared_receipt.json)
