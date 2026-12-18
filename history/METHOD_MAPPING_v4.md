# v4 diagnostic mapping

v3 remains the completed historical comparison. v4 uses existing final videos as exposed diagnostics and old-development fixed-action replay plus episode-disjoint train/validation model probes. No new backbone/action head or combined method.

AGRA: same physical state, instruction and camera geometry; raw action-path post-block8/17, separately current/future and camera; teacher stability and repeat-current references; group-normalized gradient diagnostics.

S-VAM: reuse learned-target validation and previous whole-branch wiring. New interventions alter only selected future-time semantic/geometry outputs, preserve current output/other branch/raw video, and match per-time/view RMS. Online current references are inputs to the decoder, not an independent direct fusion source.

Robust: compare noisy-GT actions and actual sampler inputs at identical action-noise times, raw queries versus head outputs, future absolute/delta targets, within-view time shuffle, and equal-budget episode-disjoint probes. No high-LR retry.

Current completion evidence: alignment/v4/evidence/progress.json.
