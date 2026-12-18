# Fixed1000 augmentation-only reference: no retraining

Prospective reference protocol, fixed before any calibrated-policy control result. Use the retained v8 augmentation-only step_01000_validation_locked.pt, seed0, on exactly the same30 cases as v13 (10clean+20OOD). CPU gate verifies original C0/head initialization, all336 parameter tensors, optimizer finiteness,308episode/999window coverage and original validation identities.

This is a new30-case evaluation of an existing null-alignment checkpoint, separate from the already locked v13 candidate30-trial protocol. The two old memory/readout30-case reference runs are reused, not rerun. No v3 final or reserved case is used; no new training or outcome-selected checkpoint.

Actual native Policy/renderer/action protocol are unchanged. Initialization comes from the original v8 runtime so the saved action/video adapters restore exactly before inference freezing. The CUDA restore audit requires every trainable tensor exact. Reset, per-chunk seeds, actions, initial state/input and all case metadata are audited. Both gains and losses are retained.

CPU preparation submits the reference evaluation only after a real checkpoint check; report depends on its terminal job. Actual states live in evidence; queued is not completed. User removed GPU-hour limits; actual PACE/Slurm limits remain. A two-hour single-job scheduling window prevents a short cold-load limit from being confused with a scientific budget. Actual allocated time is separately reported, not hidden in the original v13 stage envelope.
