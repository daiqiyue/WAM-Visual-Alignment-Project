# Matched1000 video-memory versus action-readout consistency: actual outcomes

New valid trials:60/60; paired starts:30/30.

|Model|Clean|OOD|Light|Background|Sensor|
|---|---:|---:|---:|---:|---:|
| Video_memory_consistency | 8/10 (80.0%) | 10/20 (50.0%) | 5/7 (71.4%) | 3/6 (50.0%) | 2/7 (28.6%) |
| Action_readout_consistency | 10/10 (100.0%) | 11/20 (55.0%) | 5/7 (71.4%) | 4/6 (66.7%) | 2/7 (28.6%) |

Against Video_memory_consistency:
- gain: clean_case008, clean_case009, plus_case007, plus_case025
- loss: plus_case013

Pairs share initial physical state/input and RNG rules; subsequent states naturally diverge. Real step-limit failures are retained, infrastructure failures are separate. These exposed single-seed cases neither demonstrate population significance nor validate a general OOD-near-clean claim. Full original v3 results are unchanged.

Both models use1000 updates; the original2000 plan was stopped for measured cost before any new rollout, not completed. All per-case videos are linked in closedloop_by_case.csv, including successes, losses and unchanged cases. No human semantic review is claimed.
