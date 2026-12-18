# Replaying the continuous XY comparison

Private files in personal scratch. They include simulator resets, a training motion library, raw images and projected features. Do not publish them. The bundle is a complete numerical replay from frozen visual grids and raw simulation telemetry. No new execution, scheduler submission or network is initiated by the numerical replay.

## Start here

Verify the private ZIP checksum against archive_receipt.txt. Extract it in a new private directory on storage with enough free files and space. From its continuous_xy directory in an allocated CPU job run

```sh
umask 077
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
export CUDA_VISIBLE_DEVICES='' PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --check SHA256SUMS
python -B evidence.py
```

The script checks SLURM_JOB_ID, stages the required files into a new temporary directory and runs seven calculations. No stale output table is included in the calculation directory. The full prescribed output set is compared by SHA256, including the CSVs, JSON summaries, independent reference reconstruction and direct bootstrap. Use CPython 3.10.13, NumPy 1.26.4, SciPy 1.15.3 and the same Linux x86_64 BLAS build for byte identity. The project used phase1/envs/models/bin/python on gold6226. Porting to different builds may change floating-point or compression details. Investigate discrepancies before reusing results.

## Numeric flow

1. geometry.py computes scheduled targets using a private training library, registered plans and true XY labels. It does not read success. The library is extracted from the original training files with their bank hashes checked. The roles, split and retrieval histories are in library.json.
2. accuracy.py checks the sensitivity of squared errors to extreme initial poses. It uses the old coordinate controls and true coordinates solely to describe the panel difference. This was added after inspecting new geometric means. All physical starts remain in the primary test.
3. reproduce.py uses a separate implementation of camera projection, bilinear sampling, both old heads, the full residual regressor, the direct kernel alternative, motion distances and exact rational tie-breaking. The input for this stage is xy_features.zip, with an integrity record per seed. It must reproduce all locked coordinates within 1e-9 m and every original retrieval menu.
4. verify.py checks the 129 technical and scored blocks against their route and execution hashes. It recalculates every 7D command from packet observations, the common gripper schedule, feedback and clipping. It checks triplets for the same initial state and motion. The 18 technical repeats in accept.npz are counted only for equality checks. The forward technical executions are included once.
5. mechanism.py enumerates historical two-source alternatives for geometry only. It gives stratum counts and action divergence over the common observed horizon. No missing counterfactual outcomes are inferred.
6. score.py reports all three prespecified pairwise contrasts and primary decisions. It refuses a partial dataset. estimand.py uses paired resampling at the physical-start level. audit.py independently reconstructs indicators, hashes commands again, reindexes paired resamples and checks every contrast.
7. The self-contained viewer and reports are generated separately. review.py uses the unmodified initial camera frames for preview encoding and measured wrist positions at feedback times. plots.py and summary.py depend on audited tables. typeset.py uses Mistune 0.8, Chromium and Poppler at the original site. Text and rendered artifacts are included.

## Primary keys and interpretation

For a fixed task, the local start index is seed modulo 1,000. The control worker writes batchNNN.npz for index NNN across all tasks, including both fits and four views. Index zero omits the six triplets already in accept.npz. A block contains UTF-8 JSON metadata stored as bytes, command vectors for each issued action concatenated by row and arm, and the 8D measured wrist pose at each packet start. Split the arrays by steps and ceiling(steps / 8). The three arms in each triplet are Equal, Continuous, Kernel in that order. The view index is four times fit plus 0 through 3 for clean, light, texture and sensor. A repeat is recorded only as an exact execution digest, with its forward raw telemetry retained.

rollouts.csv.gz joins on (task, seed, fold, view, arm). action_change.csv.gz and geometry_and_action.csv.gz use (task, seed, fold, view, first, second). Bit strings in goals preserve order from the simulator, including a third predicate for T6. success.csv stores rates and paired differences as fractions. The gap-change contrast subtracts clean from the mean of the edits and has no single binomial denominator. geometry_paired.csv uses physical units specified by each metric. Contributions with names ending in pp are already in percentage points.

## Raw collection at PACE

The original installation paths, render templates and job receipts are preserved for provenance. Rendering, transformer encoding, model fitting in the prior study and physics are outside the numerical replay. Recreating those stages requires the original LIBERO simulator, LIBERO-Plus rendering assets, DINOv2 weights, overlay and historical training artifacts. Never launch the historical batch wrappers into an existing results directory. No arm can access true future information. Initial simulator state for reset is necessarily available to the execution harness. The predictor and controller are distinct from that harness.

## Technical incidents

- The first full rendering array omitted the explicit mode argument. All six tasks exited before rendering new frames. The corrected invocation used the same scripts with the full argument.
- The first preflight read the name and digest columns of SHA256SUMS in reverse. Only the preflight parser changed. Its original source and input receipt are preserved.
- Two corrected renderer workers completed all frame files but reported a missing display process on virtual-display cleanup. Their Slurm states remain failed. A separate CPU job checked original complete archive digests, every member, dimensions, hashes, duplicate states, edited images and repeatability. Only after this check did the frozen encoder run.
- The first independent reconstruction tried to rescale the 81 scores by a 64-entry vector. Normalization belongs on the 64 descriptor channels before projection. Its correction changed only the independent verifier. The primary proposal file stayed byte-identical, and the failed check prevented the dependent array from starting. All unallocated cancellations and failures stay in the accounting record.

## Supplementary controls

The first 18,432 trials are unmodified. The two post hoc studies add 6,144 trials each on exactly the same inputs plus six replay checks per arm. They condition on the same starts and fits. No result from a reserved case was read. The follow-up files have independent receipts.

* transfer/plan.md fixes the target-task exclusion rule. transfer/freeze.py verifies archived leave-task-out coefficients against the clean training records. transfer/assess.py reconstructs all proposed coordinates independently from frozen grids and the archived coefficient file. The original fitting inputs remain in the preceding study.
* blend_plan.md defines a post hoc geometry comparison. assay.py constructs the closest mixture to the prediction before opening test labels, then uses those labels only for a geometric diagnostic. mixture.js enumerates faces of a product of simplices with a supporting-plane bound. synthetic.js covers 90 geometries and 4,050 vertices. The results use Node v24.22.1, single-thread BLAS and the same CPU model as the primary audit. The two QR calculations are checked against the original, uncompressed paths.
* projection/plan.md fixes the subsequent closed-loop test. Its proposal generator loads only the image-predicted projections and original reference decisions. It omits the diagnostic oracle. The controller checks every initial physical signature, executed command and final goal predicate. Only the numerical verifiers reconstruct the full feedback controls after physics.
* The initial submission request for the projection array met the per-user Slurm submission limit. It created no array. Job 7761042 completed, then its exact locked predictions were executed by 7761053 after the previous array freed slots. No successful trial was dropped or repeated to improve the result.

For the two supplements, after verifying the ZIP and executing the main numerical replay, set NODE to the absolute path of a local Node executable if it is not available through PATH. From the extracted directory with the same environment as above and eight allocated CPU cores, run

```sh
python -B recheck.py
```

The script recreates the full geometric comparison, both supplementary trial tables, all paired summaries, their bootstrap intervals and control telemetry checks in an empty temporary directory. It compares fourteen outputs byte for byte. It does not submit Slurm jobs. finish.py regenerates the five-way tables and paired contrast plot. inspect_extra.py renders viewer.html offline. Run revise.py to generate study.md from the preserved draft and the finalized tables, then typeset.py to render the paper. The original main-only viewer is explorer.html. The extended viewer is viewer.html. Browser rendering is machine-dependent and separate from the byte-level numerical replay.

The theoretical bound and the analysis of outcomes grouped by the bound are diagnostics. Only the frozen projected layouts have executable control results. The oracle credit is always restricted to ground-truth geometric error on the registered plan, with no assigned completion outcome.

