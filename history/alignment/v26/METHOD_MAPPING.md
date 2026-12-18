Actual evidence: CPU6945392 passed; H1006945480/CPU6945481 completed454 GPU seconds, including exact baseline336/optimizer/RNG/native-action zero parity, positive video/reader gradients, both336 restores and repeated native sampling. New full5000 GPU6945763 independently startsC0 and is running; first16 fields exact to smoke. Native40 revision2 CPU6945811 passed, postfull dispatch6945860 queued. No new control rate;142 and method-specific plots/videos still not connected.

# v26 mapping

| Component | Adaptation | Required evidence |
|---|---|---|
| Main policy | Same336 native policy LoRA/readers,rawH17+reader(H_l),8 depths |Actual zero16 full-state/native action parity |
| Input | Current two RGB views and original future Gaussian positions |No true future in covariance branch;future equality/positions checked |
| Auxiliary target |Stop-gradient own clean channel covariance per actual memory |CPU target gradient absent;actual video/reader gradients |
| Objective |Relative squared covariance Frobenius discrepancy,FP32 |Independent NumPy covariance,finite-difference gradient,BF16 cast tests |
| Original versus ours |Batch covariance/both-domain gradients/raw scaling versus correlated tokens/detached clean/relative scaling |Intentional differences,no original-paper replication claim |
| Training |Same action/video losses,LR/data/split/order/5000 |Actual protocol,prefix,coverage and restoration |
| Deployment |Unchanged full positional memory/native expert;no covariance loss online |Repeated native4-step sampling,all hooks removed |
| Comparison |Matched v21 Aug and Uniform Memory,one seed40 cases |All-case starts/RNG paired,real520 failures retained |

The covariance teacher is a statistic of this model's clean branch, not DINO/Theia/S-VAM generated-future supervision. True future RGB remains only in the original video FM. A change in covariance or action output alone will not establish an OOD benefit.
