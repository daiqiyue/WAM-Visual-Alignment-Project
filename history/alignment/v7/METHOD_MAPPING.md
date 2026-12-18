# v7 mapping

- Native C0 action base: frozen; rank8 attentionLoRA trained.
- Multi-depth input: eight independent residual MLPs, zero output initialization.
- H8: receives frozen patch-teacher loss and contributes directly to action memory.
- Theia/DINOv2: fixed native preprocessing, loss-only real-frame targets.
- Video: rank8 Q/V LoRA; original action/videoFM retained.
- Controls: identical residual/head/video update scope without alignment.
- Residual adaptation differs from original AGRA and the v6 fresh-head architecture.
- Completed2000-update development: control clean10/10,OOD15/30; both teachers
  clean9/10,OOD16/30, with identical gain/loss cases. No credible general OOD
  benefit is established. See completed_findings.md. Additional training is
  not automatically inferred from decreasing teacher loss.
