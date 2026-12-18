# Private replay guide

All paths in this guide are relative to site_value. The bundle contains coordinate labels, projected grids, pre-existing controllers' selected records and training motion data. Keep it private. Use a new destination, compare the ZIP digest against archive_receipt.txt and verify SHA256SUMS before executing anything. The standard numerical entry point is verify.py. Run in an allocated CPU slot. This directory never needs GPU access, a policy service, network access or a simulator.

```sh
umask 077
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
sha256sum --check SHA256SUMS
python -B verify.py
python -B sanity.py
```

Use the same x86_64 CPython 3.10.13, NumPy 1.26.4 and SciPy 1.15.3 build with assertions enabled. The PACE run used phase1/envs/models/bin/python on gold6226. Different BLAS, archive or compression libraries may cause byte differences. The additional controls compare with the supplied outputs before writing. To review a different environment, use a new private scratch copy. Never patch a manifest to suppress a mismatch.

## Execution sequence

- stage.py is for original data provenance only. It requires the prior private combined_errors.zip, weight_features.zip, project episode split and two original feature manifests. It checks archived digests and label predicates, then emits the disjoint input bundles used here. Replay starts after this step. Its local references are not portable. The first staging job tried a grid archive lookup in the image archive index. The source and failure are preserved. The correction checks the complete list and individual digests of 768 grid members. The fit submission returned a scheduler timeout, but accounting confirmed that job 7759016 had run successfully. No duplicate was submitted.
- verify.py populates a fresh temporary directory with just the hash-checked inputs and numerical scripts. It regenerates the visual location fits, residual model and scalar calibration, controlled predictions and scoring, external decisions and supported edges, sparse-log diagnostics, geometric comparisons, endpoint analysis and audit. It compares all 26 files to their supplied originals. replay.json gives exact membership.
- sanity.py runs after inspection of the primary results. It compares all proposed XY coordinates with the old geometric reports, training means, a direct kernel prediction and the no-kernel residual model. Its five outputs describe coordinate estimates only. No proposal in *_continuous.json.gz is a command or an execution. The final appendix reports these exploratory controls.
- The PACE wrapper task.sbatch uses fixed installation paths. For replay in a different location use the commands above. The figures and draft are included as finished files. Plotting uses Matplotlib and the local typesetter uses Mistune 0.8, headless Chrome and Poppler. Their binaries are outside numerical replay.

## What a row means

Every validation id names one query, visual fit and motion reference. A development id names one physical start, visual fit and view. The latter uses independent indices and starts at zero. Do not join these sets. Within a task and fit a bit chooses Original in place of Equal. Site zero is the least significant bit. heads.json.gz lists the landmark indices in each site. At T6 the stove switch moves two coordinates together. Missing masks in the development logs are unobserved.

full.csv contains every selected mask, measured success, coefficient loss and differences on validation. sites.csv gives coefficients for individual sites. validation_geometry.csv.gz and dev_geometry.csv.gz give scheduled geometric errors and distinguish estimated and hindsight choices. motion_pairs.csv holds the two complete bit strings per validation query and visual fit. The leftmost digit is the outcome for mask zero and each subsequent digit increments the mask number.

panel.csv.gz gives bounds and end contrasts per input. paired_edges.csv.gz contains all supported one-site pairs, where change is half of the signed success difference. risk_bounds.csv.gz gives risk bounds and design variance for observed or missing cells. The two *_endpoints.csv.gz files give choices between complete layouts. specificity.csv.gz compares with the expected decision of another start in each matched group. matched.json recomputes the comparison frequencies inside each draw. The separate controls.json and *_controls.csv.gz contain mean squared horizontal distances in mm². In the controls files the field mean refers to the constant coordinate from the relevant training subset.

The 20,000 resamples use whole episodes or starts within each fixed task. The local edge summaries condition on inputs and physical starts with an available edge. The per-site success bounds always include the full population. The endpoint and donor analyses, geometric assignment checks and simpler coordinate baselines are exploratory. They never alter the decision test in protocol.md.
