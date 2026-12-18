# One-episode renderer-level background-pair probe

This diagnostic changes no current v13 model, training data or evaluation protocol. It tests whether both clean and changed-table images can be rendered anew from exactly the same cached raw MuJoCo state. It does not use a rerender as the counterpart of an existing LeRobot RGB frame: that join previously failed and remains unverified.

Fixed training episode6/rawdemo1, three pre-existing quarter/middle/three-quarter probes, two cameras, one fixed procedural texture. No action policy, teacher, new rollout or training update. Model physics, state, camera transforms and segmentation must match exactly; RGB changes/locality are recorded without selecting attractive examples. Only table_visual may use the changed texture.

GPU/GL work occurs only on the Slurm-allocated device using the already verified EGL-to-CUDA binder. Both models are built from the same rebased public XML; only a texture pixel buffer changes in memory, never the source assets. Images, masks, XML and texture bytes go to team storage.

Even a successful model-level pair probe is not native-policy RGB fidelity or permission to train on it. No dataset-original clean pixel equality is claimed. New-render domain and any downstream extra-data control must be explicit before a training experiment.
