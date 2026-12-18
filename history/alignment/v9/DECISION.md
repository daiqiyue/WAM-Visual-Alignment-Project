# v9: corruption-coverage paired memory alignment

The completed v8 continuation gives clean10/10 for both4000 models, but OOD15/30
without consistency and16/30 with consistency. More training reduced OOD from
17/30 and19/30 respectively. Memory discrepancy improved16.04% at4000, while
augmented validation improved3.19%; neither establishes robust control transfer.
Sources: ../v8/continuation/completed_findings.md and its immutable raw evidence.

Only one new experimental factor is admitted: the **training augmentation
distribution**, shared by a new no-consistency control and consistency method.
The previous source audit confirms that official Plus sensor corruptions affect
external RGB and use blur/fog families; v8 instead applied photometric changes
and additive Gaussian noise independently to both cameras. This is a known
coverage difference, not an established causal explanation of failures.

The prototype keeps the original v8 augmentation exactly on probability0.5 of
samples. Otherwise it chooses uniformly among motion blur, Gaussian blur, zoom
blur, fog and glass-style blur on external RGB only, preserving wrist RGB. These
are inexpensive custom approximations, NOT bit-exact official Plus operators.
They preserve the nominal image grid and camera/time order; blur/local distortion
mix or move pixels, so exact pixel correspondence is not claimed. Their formulas,
strength range[.2,1], and metadata are explicit in augmentation.py. No case IDs,
Plus images, heldout textures, future observations or action labels are consulted.

Keep Cosmos-Predict2.5/C0, warm native action expert, action/videoLoRA, eight-depth
reader, LR1e-5, coefficients0/.1, action/video objectives, normalization, horizon8,
native4-step inference and data split unchanged. Both models start independently
from originalC0, NOT v8 trained weights. The new augmentation-only control must
be trained; the old v8 control is not a matching control for this new recipe.
This is a new coverage experiment, not an original S-VAM/AGRA/Robust-WAM replica.

CPU primitive invariants have actually passed: deterministic replay, local RNG,
no future access, original branch bit-exact, unchanged wrist for the optical
branch, readonly originals and valid uint8 outputs. The100 seeds reuse one
synthetic fixture, not100 demonstrations. This does NOT establish image quality,
semantic label preservation, training throughput, or policy performance.

Next execute a fixed real-training-frame check: first eligible train episode per
dataset task, three eligible-window phases25/50/75%, all5 optical families and
the original augmentation, with all examples retained. Do not select attractive
examples or add validation episodes to train. Inspect camera order and visible
scene content; store image assets in team storage, code/logs in personal scratch.

Only after real-frame checks pass, run a bounded single-GPU correctness/cost smoke
with restoration, gradient and same-noise checks. Plan2000 updates per arm over all
308 eligible train episodes, with the existing episode-disjoint validation. Freeze
the recipe, stage list and old40 development cases per model before any new control
outcomes. Reserve140-case evaluation remains unused; no new three-seed formal run.

Proposed v9 cap18000GPU-seconds; allocations900smoke+10800training+5400evaluation
=17100 maximum, admitted only after measured cost fits. These are planned limits,
not completed use. The old v8 phases cost25505seconds/7.0847GPU-hours separately;
do not reset or hide that bill. No new GPU job has been submitted for v9.

Pre-GPU resource refinement: smoke allocation600→900seconds accounts for two cold model loads and five-family gradient probes. No new GPU/control outcome was inspected for this revision; total17100seconds remains below18000. The earlier draft run plan is preserved in evidence.
