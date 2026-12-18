# Search the full wrist grid from an external-camera query

The v176 two-candidate experiment gave the geometry comparator both candidate wrist coordinates, and it almost perfectly assigned the two objects. This follow-up tests a different question with the same original episode split. Query a local patch at one known external-camera object position, and search all 196 native current wrist cells. The ground-truth target wrist centre is read by the independent scorer after inference. The test uses a privileged external object query for diagnosis. It is not a deployed object detector or a new control result.

Train only on the original clean paired-camera observations. Fit an absolute camera mapping from original external and wrist descriptors, with each train episode contributing equal total weight. Report four fixed methods: the geometry/proprioception regression, raw appearance, fitted appearance, and fitted appearance fused with a fixed spatial prior. On held-out episodes report per-window and episode-macro pixel errors, hits within one native cell, and the same-kind subgroup. Validate that the original policy weights and native memory routing are preserved. No optimizer step or visual perturbation is used.

The CPU fixture for the 196-cell search and geometry fusion passed. CPU `7203959` freezes the original labels and GPU `7203960` with independent CPU `7203961` is submitted. No results yet. [Scheduler receipt](submission.json)

## Independent result

On 466 original held-out queries the geometry-only baseline put 214 in one token and had 24.63 px episode-macro mean error. Fitted appearance alone put 146 in one token and scored 75.62 px. The fused readout put 284 queries in one token and scored 21.25 px. On 48 same-kind queries the fusion got 12 versus 7 within one token, with similar mean error (38.35 vs 38.86 px). The failure of visual-only retrieval remains present. This is an observed localized readout advantage over geometry without the two known wrist candidates, with a privileged external query, no policy update and no new score. [Verified metrics](verified.json)

An independent paired resampling by original demonstration found mean fused-minus-geometry error −3.38 px with a descriptive 95% interval of −4.83 to −1.93 px, 30 of 40 demonstrations improving. One-cell accuracy increased by 14.58 percentage points when episodes receive equal weight. These measurements use the same privileged external query and the original clean validation split. [Paired readback](paired_episode_readback.json)
