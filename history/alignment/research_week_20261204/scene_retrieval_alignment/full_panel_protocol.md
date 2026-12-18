# Frozen visual retrieval on the full existing development panel

Evaluate the already-frozen dual-camera DINOv2 scene retrieval policy over the established 20 clean and 120 LIBERO-10/Long Plus development starts. All 140 starts and variants were exposed before this expansion. The old 40-case result motivated the expansion. The remaining 100 cases are a fixed breadth check of the same policy. Separately report the old 40, the new 100, and the combined panel. Reserve final holdouts.

Keep the original clean demonstration bank, DINOv2 readout, nearest-layout selection, eight-action packets, wrist feedback, and original v184 fallback. Use the specified seed, initialization, horizon and perturbation per case. The readout and bank use original unperturbed training episodes. This expansion fits no parameters and consumes no Plus inputs for training or policy selection.

Reuse the existing native v184 comparator and the 40 earlier retrieval trajectories only after validating their case specs, evidence hashes, and canonical start contracts. The retained primary result consists of one successful evaluation or one valid task failure per arm and case. An infrastructure reset error is excluded and may be retried on the same locked case. Preserve actual action arrays and termination metadata.

Report clean and category rates, paired gains and losses against native v184, and the clean-to-OOD success gap. A positive result on the new 100 cases is required to interpret the old 40-case gain as a broader effect. This development check precedes any fresh confirmatory evaluation.
