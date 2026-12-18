# How much of a proposed displacement reaches the robot?

Exploratory mechanical measurement, written after the first pilot passed and before reading any task scores from these four guided arms. Do not change the policy, sampler, checkpoint, cases, stopping conditions or score. This diagnostic addresses a different question from the closed-loop test.

For each B trajectory consider only full blocks ending at or before its first positive grip command. If the arm never closes, consider all completed blocks. Among those with nonzero gain take the largest gain, with the earliest as tie breaker. This is a retrospective local test of a strong correction. Report absences. It does not measure the typical block. For all A/L/C/B, use a separate common-state diagnostic at the first strictly positive gain, when histories and nascent samples must agree. Match the common prefix. These use no new model evaluations.

Rebuild each selected simulator state from the verified reset and replay all preceding commands without rendering. Require the recorded wrist trace at every step. Compare four eight-step continuations from that exact prefix.

- Raw is the original head output at this same state under the same seeds and video memories.
- Guided is the actual policy execution.
- Direct adds the requested planar change to the raw physical commands, clipping to legal component bounds. Keep the raw orientation, height and gripper. This is a local reference for the effect of skipping denoising on the correction.
- XY uses the final guided planar commands with raw actions on the remaining axes. It measures the local contribution of other axes changed by denoising.

Require common physical state digests. Stop on simulator completion. Handle early endpoints at the common length and report them separately. Measure the wrist shift from raw, signed progress toward the arm's image-predicted point relative to raw, and the projection on the intended wrist shift. The intended shift is the request multiplied by the clean response kernel. Do not treat proximity to the policy's own predicted target as task success. No extra task rollouts. Never select a setting on this analysis.
