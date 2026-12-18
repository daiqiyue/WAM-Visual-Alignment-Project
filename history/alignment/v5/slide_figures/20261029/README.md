# Slide figures from preserved v3/v5 evidence

Main result: `svam_vs_c0_ood_zh.png`; dark Chinese: `_zh_dark.png`; English: `_en.png`.
Each also has SVG/PDF exports. Labels are actual pooled counts, not independent rollout-seed estimates.
C0 is one released policy; S-VAM pools three trained policies. Same fixed LIBERO-Plus Long visual subset.

`svam_future_alignment_loss.png` shows all saved train-probe/validation future-feature MSE points.
The missing seed0/1500 point is not fabricated. Lines join measured markers as visual guides.
Targets use generated video, while repeat-current is an offline teacher reference, not the closed-loop intervention.
Full optimized T0–T4 MSE, future-only metrics and their three-seed means are in the CSV/JSON.
Policy-stage alignment_loss=0 means no auxiliary term is computed, not perfect feature alignment.

Rebuild on CPU with the existing models environment, setting MPLCONFIGDIR and XDG_CACHE_HOME to writable /tmp folders.
No policy inference, training, download or Slurm job is involved; original source files are hash-checked unchanged.
