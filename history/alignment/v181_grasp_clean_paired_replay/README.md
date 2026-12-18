# Physical readback of the one new clean success

The paired grasp-region evaluation used the same native protocol in all 20 clean cases. Its sole changed result was `clean_t02_i08`, where the detached policy timed out at 520 steps while the aligned policy finished in 232. This replay only uses the two actions arrays already captured, verifying exact stored initial state, all actions and the original termination. It measures original simulator contact timing, moka-pot motion and goal predicates. It does not execute a policy, train on test observations, or add successes. This selected case is diagnostic.

H100 `7204453` and independent CPU `7204454` have been submitted. The fixed plan declares the case, both action hashes and same physical starting point. [Slurm](submission.json) · [Locked actions](plan.json)

The first GPU allocation ended before delivering any recorded command. The exact RGB start guard rejected its renderer output. Its log and empty results remain. The retry keeps the same immutable plan on an H100 node that previously passed this exact scored clean case. No scoring or training was launched by this diagnostic. [Retry jobs](retry_submission.json)

## Verified mechanics

The retry reproduced both archived terminations, actions and exact starts. Both policies turned on the stove at step 85. Detached contacted the moka pot at step 165 but had no sampled bilateral contact, never moved it 2 cm, and raised it at most 0.74 cm. Aligned made sampled bilateral contact at step 176, crossed 2 cm of motion at step 188, rose 10.87 cm, and put the moka pot on the stove at step 232. This documents the interaction sequence for the one selected clean case. It supplies no new rollout result or OOD inference. [Independent mechanics](paired_mechanics.json)
