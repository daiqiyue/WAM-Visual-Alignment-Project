# Next check — planned, not run

The paired512-update probe completed GPU/CPU validation. Increasing only bridge LR1e-5→1e-3 improves four-window auxiliary fit by0.19% only, worsens heldout auxiliary slightly and actionFM by5.86%. Do not launch a larger highLR cohort or sweep moreLRs from this evidence. Existing native20k comparison continues unchanged.

Investigate whether the fixed readout makes its teacher targets hard to fit. This is an analysis of the existing adaptation, not a policy change or a claim of a code bug.

Use the same four clean training indices[0,31,63,95], windows episode190:frame12, episode197:frame19, episode253:frame7, episode181:frame40. Use existing fit-check seeds[700000,700100,700200,700300]+index. These remain four windows, not16 independent demonstrations. Reuse actual pretrained VJEPA2, fixed R and full released C0, no downloads.

GPU capture, no optimizer or weight updates:

- Use v72_native_anchor.core.Runtime and original action-conditioning forward. Assert common C0 trainable fingerprint and unchanged weights/readout afterward. All eight initial memories must equal H17; use first actual action reader only.
- Capture the output of the existing anchor_readout.norm with a hook under the exact BF16 autocast used in representation_loss. Save only this small normalized field, actual native readout prediction and corresponding true labels from core.labels(...,future). Do not cache multilayer hidden states or the dataset.
- Preserve exact current/future, external/wrist and spatial token ordering; assert hook/prediction/label shapes rather than guessing. Match the mean native auxiliary loss to the completed v76 common_initial_fit.json (0.45921129919588566) before interpreting new analysis. Current/future labels are supervision only and must not enter C0 conditioning.
- Save raw teacher labels once/window plus compact normalized fields for the fixednoise draws (tens of MB), in Shared with whole-directory400GB check. Native BF16 predictions and an ideal FP32 linear-map reference are distinct. No gain/precision/normalization/head changes, no simulator rollout.

CPU analysis:

FrozenReadout is nonaffine LayerNorm2048 then linear2048→1024. Confirm actual types/shapes/eps. For an ideal continuous input z to linear R, mean(z)=0 and norm(z)^2<=2048. Let A=W-rowmean(W) and t=teacher-b. A per-token optimistic MSE bound solves min||Az-t||^2 subject norm(z)^2<=2048; nullspace permits filling radius while retaining zero mean. Using eigenvalues of A A^T, solve nonnegative dual mu by bisection; do not replace missing target data with validation means from different windows. Check KKT/norm conditions, feasible/infeasible toy cases against an independent optimizer, and floor<=actual matched FP32 MSE within numerical tolerance.

Report spectrum/conditioning, required minimum normalized-input norm, ideal MSE floor and measured MSE/auxiliary/cosine, separated by time/view/window. The bound relaxes neural capacity and context/noise restrictions: headroom does not prove learnability. It idealizes continuous FP32 readout and is not a strict native BF16 bound. Native-vs-FP32 differences alone do not identify BF16 as a fault. MSE is not the trained SmoothL1+(1-cosine) loss, so do not call an MSE floor a floor on the full objective.

Suggested legal allocation: one H200, ece/coe-ice/coe-gpu,8CPU96GB,30minutes, original v6.stage and ownjobtmp cleanup; CPU eigensolver on ice-cpu4CPU8GB15minutes. Validate current Slurm permissions/resources before submission. No automatic follow-up training. The question is fixed-map target feasibility; not an OOD-control improvement test.
