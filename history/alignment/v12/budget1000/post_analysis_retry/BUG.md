# CPU reporting guard correction

Original6871333 FAILED/1:0 at compare.py:21, asserting Slurm COMPLETED. The real GPU job6870164 ended TIMEOUT, after both model statuses committed30/30 and the main CPU audit6870165 verified60/60 valid cases and30/30 exact starts. Original source, log and protocol remain preserved.

Retry accepts COMPLETED or TIMEOUT only after all60 metadata hashes, both complete model statuses and both CUDA restore proofs pass. It retains the TIMEOUT label and all true step-limit failures; it performs no GPU calculation or rollout. This corrects reporting logic, not the policy or method.
