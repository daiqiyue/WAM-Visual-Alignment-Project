# Same-position distractors in metric wrist alignment

The prior alignment loss masked historical patches within two cells of the true historical point to avoid ambiguous negatives. That rule also removed the historical patch at the query's unchanged pixel position for 314 of the 461 held geometry correspondences. In these pairs the actual geometric point moved across cells. The held test ranked across every historical patch. The mean rank worsened in both the masked and retained groups, so exclusion does not explain the previous result by itself. [Measured mask audit](mask_audit.json)

The new loss retains that one competing patch inside its negative set. All other candidate exclusions, temperature, target geometry, action and video losses, and both arms' 128 clean windows remain the same as the prior qualification. Both arms restore the same native 5k parameters and optimizer. The previous rule's insensitivity and the revised rule's sensitivity to this distractor are tested by varying only the selected historical feature. Past features remain detached and direct gradient is confined to the current wrist slice. Independent verification uses the same 461 track points and 142 clean sampled action windows. GPU 7199411 and verifier 7199412 were submitted. No output from Plus is used, and no new closed-loop result is available. [Frozen change](qualification_lock.json) · [Jobs](submission.json)
# 完成结果

H100 7199411 和独立 CPU 7199412 均已完成。两组各实做 128 次更新并通过恢复验证。461 个固定验证点的平均匹配名次由 51.46 变为 51.59，Top-1 由 112 变为 111。目标损失略降，匹配排名没有改善。候选未通过资格条件，未启动该候选的长训或闭环评测。[独立核验](verified.json)

