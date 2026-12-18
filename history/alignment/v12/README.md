# v12: action-conditioned visual-readout consistency

Independent C0 initialization, original native action expert and eight residual
video readers. C0 saw `libero_all`; posttraining remains LIBERO-10 only.

The prior best 2000-step development self-consistency arm reached clean9/10 and
OOD19/30; Theia augmentation reached9/10 and18/30. These exposed small subsets
do not establish a stable general robustness improvement. Extending unchanged
Theia or S-VAM is not supported by the completed control evidence.

This experiment changes the location of v8's per-token relative-MSE alignment:
from eight video memories to the eight visual updates that action
cross-attention actually adds to its residual stream. Capture zero-based blocks
0,2,...14 after attention output projection and native configured dropout,
before residual addition and FF. The native stream has nine tokens: one state
followed by eight actions. Align only the trailing eight action updates;
preserve original action PE0..7, dropout modes, masks and all inference rules.
The actual DiT-B inner dimension is read from the model, not assumed1024.

The moving clean-student target is detached; the augmented student shares the
same video future noise, native noisy-action input and diffusion time. Training
still uses the original supervised noisy-GT-action FM in both branches; these
labels/clean targets never enter execution. There is no additional teacher,
projector, query, or inference hook. This is an independent adaptation, not a
claimed reproduction of Robust-WAM or S-VAM. Unlike video-memory consistency,
the auxiliary loss directly updates native action attention LoRA as well as
video/bridge representations; report that difference explicitly.

Retain exact v8 photometric/noise augmentation,0.5clean+0.5aug action FM,
original clean video FM,relative MSE coefficient0.1,LR1e-5,freeze scopes,
308 training episodes,window sampler,episode-disjoint validation and fixed2000
endpoint. All weights start from C0, never previous learned policies or smoke.

Admission is staged: actual native-head CPU test, then one16-update H100 smoke
with gradient, original initial-loss parity, complete parameter/loss/RNG restore
and native four-step inference. Full2000 and closed-loop evaluation need actual
throughput and budget evidence. At entry v10+v11 used11737 GPU seconds, including
failed readout408 and successful repair349; the existing18000-second cohort cap
is not reset. The smoke alone has a720-second cap. Full/evaluation prospective
caps are not authorization to exceed the remaining6263 seconds.

Before GPU work freeze40 existing development cases and a deterministic
30-case fallback (all10 clean plus two OOD per task). Select40 if actual cost
permits, otherwise30 uniformly before new outcomes; never filter by policy
success. Reuse matched old control results. The140 reserved cases remain unrun,
and v3 formal results remain unchanged. Model/assets go to team shared storage;
code/logs/source evidence remain personal. See STATUS.md and RUN_PLAN.yaml.
