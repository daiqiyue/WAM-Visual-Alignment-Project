# Reproducing the appearance transfer experiment

This directory contains private images, motion and state data. Keep it on authorized storage. The source model and earlier experiments stay frozen. Nothing here requires a remote API. The numerical replay does not train a model or start new rollouts.

## Numerical replay

Check the outer archive against archive_receipt.txt. Extract in a new directory with sufficient space and file count. Within the extracted appearance_transfer directory verify SHA256SUMS. The original replay ran in an allocated Linux CPU job using gold6226, phase1/envs/models/bin/python, Python 3.10, NumPy 1.26.4, SciPy 1.15.3 and single-thread BLAS. Exact numerical and compressed bytes depend on the environment.

~~~sh
umask 077
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
export CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --check SHA256SUMS
python -B replay.py
~~~

The script stages inputs in an empty temporary directory. It checks seven computations against 24 saved outputs. No old output is staged as a current answer. See replay.json for the complete input and output lists. The additional model files included at packaging are heads.json.gz, coefficients.json and kernel.npz. Their SHA256 values are pinned in route_lock2.json. Do not rerun the original collection wrappers in the evidence directory.

1. geometry.py reconstructs the scheduled wrist trajectory, physical-site error and geometry intervals. The 18,432 calculated layouts include Equal, which contributes locations and heights internally. Equal is never executed as an arm here.
2. reproduce.py recovers frozen candidate grids, calibrated sampling, kernel regression, head outputs, the residual mapping and all 6,144 reference choices from an alternative numerical implementation. It reads no success table.
3. verify_pair.py verifies the original 12,288 simulations from 33 blocks of raw telemetry. It checks 12 additional reverse-order replays without counting them. It reconstructs every command using the measured feedback, reference and clipping rule.
4. statistics_new.py constructs the paired tensor in block, task, physical slot, fit, appearance and method order. Each of 20,000 draws resamples 32 blocks. Intervals are for frozen choices and the specified generator. Never count edited conditions or fits as independent physical starts.
5. swap/assess.py independently verifies the exchanged positions, six extra duplicates and all 6,144 additional controls. It checks the within-pair identity and all three possible matchings for geometric error. The alternate matchings have no simulated outcome. For analysis use all_comparisons.csv, which names both methods for each contrast. In the low-level swap/gaps.csv the generic numeric columns continuous and kernel mean the first and second arm respectively, as specified by the contrast column.
6. metric.py decomposes the error change into the common wrist metric and the interaction with the difference between metrics. The check uses each start's entire scheduled horizon.
7. audit.py parses terminal task predicates directly from every physics record. It independently recomputes 54 point and interval values with integer block sums and resampling multiplicities.

## Reading a record

Each row is keyed by task, seed, fold, view and arm. Block is (seed modulo 1000) divided by four with integer rounding down. Slot is seed modulo four. For main telemetry, batchNNN.npz contains a full block except six first clean pairs in accept.npz. For exchange telemetry, swap/recordNN.npz contains seeds whose within-task index has remainder NN modulo 32. Its file index is unrelated to the statistical block. Decode the JSON byte array. Split the commands and wrist matrices in the listed order using steps and ceiling(steps / 8). The first observed wrist pose and the selected demonstration are identical across methods. The subsequent trajectories can diverge.

## Reproduction boundaries

The private package supports independent numerical reconstruction from feature grids and sensor telemetry. Original rendering and simulation also need the local LIBERO installation, original dependencies and cluster environment. An H100 is needed for the specific original frozen extraction script. The test changes only simulator appearance using templates.py and draw.py. The generator uses neither reserved templates nor real test images for fitting. The code for a specific cross-start intervention reads two predicted layouts, and its output is a diagnostic.

## Infrastructure history

Six complete render archives survived the initial check failure. Checker job 7761400 passed the full configuration to the texture generator and raised KeyError for waves. Its dependencies were cancelled without starting. checks_fixed.py passed only the material subdictionary. The new CPU job 7761462 checked the same archives and allowed extraction. The original checks.py and correction.sha256 are included.

The first attempt to write exchange predictions in job 7761516 raised a JSON array serialization error. No proposals file was created. The replacement writes the array as a list, with all other generator code unchanged. Both source versions and both locks are retained. Job 7761685 recomputed all floating-point values, selected motions and displacement hashes with exact equality before the first exchange simulation. Valid control failures remain in all tables.


The first PDF build in job 7761852 triggered the page-overflow guard. The revised layout in 7761968 passed nine pages, four figures and seven tables. The initial PDF is retained as layout_7761852.pdf. The reported values did not change.
