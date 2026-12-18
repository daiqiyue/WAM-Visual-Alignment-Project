# Live execution observation

2026-11-20T06:12:15.775593+00:00

| Method | Slurm state | Phase | Last logged total step | Added retained updates |
|---|---|---|---:|---:|
| none | COMPLETED | GPU_completed_CPU_pending | 20000 | 19984 |
| current | RUNNING | validation_full | 20000 | 19984 |
| future | RUNNING | training | 19930 | 19914 |

Each total20000 includes its own qualified16prefix. Main not completed; no new rollout scores.
Originalnone7177018failedbeforeupdates (424GPUseconds); replacementnone7177286 is independent same-plan recovery. Full error retained in runtime_recovery/.
CPU7176964 waits all3 current valid execution handles, then strictly requires all3completed-model receipts.
Originalteacherjobs were stopped before firstmilestone for a CPU-reproduced masked-target diagnostic assertion. Their original logs, discarded updates and8317allocatedGPUseconds are preserved in runtime_recovery/masked_diagnostic_review/original_disposition.json.
Replacementteacherjobs are gated by CPU7178524 and preserve original driver/loss/data/optimizer/20000budget, with a separately hashed diagnostic-only amendment. No failed32 continuation. Never restart due observationtimeout.
