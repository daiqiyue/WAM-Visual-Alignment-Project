# Method mapping

| Component | This baseline | Evidence / remaining gap |
|---|---|---|
| Video encoder | Released frozen Cosmos-Predict2.5-2B C0 | Actual full-C0 GPU extraction completed; released C0 saw libero_all |
| Action inputs | H8/H17/H27, 784 native tokens per layer, both times/views | Actual GPU training8-reader/position check passed; final deployed4-step inference still pending |
| Action head | Fresh width160/16blocks, all 6,538,088 parameters trainable | Actual full-C0 GPU16updates/nonzeroAdamW/RNG/nextupdate replay passed;20k training running |
| Training | Clean LIBERO-10 only; 308 train / 71 validation episodes | Fixed metadata covers all episodes and three stages; actual used windows logged separately |
| Alignment | None | Baseline, not an AGRA method; video is explicitly frozen |
| S-VAM compatibility | Same-shape layer input interface only | Actual decouplers/reference/fusion/closed-loop not run |
| AGRA compatibility | Head reads layers that could be aligned | End-to-end representation update and teacher mapping not implemented in this baseline |
| Control claims | None yet | Need full training, exact restore, deployment and clean/OOD evaluation |

Differences from v107 include architecture, projection/normalization, freeze scope, batch, exposure and LR. They are system-level differences, not a single-loss comparison. No Plus augmentation, Plus images, new teacher or action-innovation weighting is used in training.
