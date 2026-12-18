# Frozen-policy compute

The frozen checkpoint, full 56-case exposed panel and separate two-case prompt comparison consumed 4.268 allocated H100 hours. This uses wall-clock time of each actual GPU allocation from Slurm. CPU verification and earlier physical replay costs are outside this accounting.

| Scope | Completed jobs (H100 h) | Failed jobs (H100 h) |
| --- | ---: | ---: |
| Two-case transport | 0.153 | 0.109 |
| Two-case prompt-only | 0.081 | 0.341 |
| Full exposed panel | 1.933 | 1.651 |

A failed job can leave individually valid completed traces. All verified traces were retained with their action hashes. Recovered missing traces contribute their replay allocation hours. [Slurm records](/path/to/reports/cosmos_contact_deadline_recovery_20261214/native_runtime_slurm.psv)
