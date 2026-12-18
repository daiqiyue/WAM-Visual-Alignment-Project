# v10: test Theia supervision at the native action-memory layer

The completed v9 result is clean9/10 for both models and OOD15/30 versus16/30.
Both expanded-coverage models are below their original-augmentation v8 references.
Lower own-student memory discrepancy did not establish useful OOD transfer.
Do not continue that unchanged recipe or expand it to formal seeds/heldout cases.

One new comparison is admitted: the auxiliary Theia source changes from H8 to
H17, the tensor explicitly used as the base of every warm action memory in
`v7/readout.py`. H8 already affects the policy through its residual reader and
upstream video parameters; this is a layer-choice experiment, not a finding that
the old implementation was disconnected or wrong.

Keep the original v7 Theia teacher, projection head, freezing/LoRA rules, native
action expert and eight-depth reader, objectives/coefficient, LR1e-5, original
LIBERO-10 split/sample schedule, seed0 and native inference protocol. Use the
same unaugmented training recipe as v7, not the changed v9 augmentation recipe.
The matching references are the completed v7 baseline and H8-Theia checkpoints;
do not call v9's differently augmented baseline a matching control.

The new policy starts originalC0 independently. It inherits no trained v7/v9
parameters. The released C0 previously sawlibero_all; posttraining staysLIBERO-10.
The loss still uses the existing two-view/two-time784-token protocol, RGB target
offsets[0,2], same spatial ordering and original future-valid mask. Future teacher
targets enter only the loss. No position/time/normalization interface is changed.

The implementation passes a private dictionary to the inherited auxiliary loss:
its legacy key8 points to the selected tensor. The original dictionary given to
the action-memory bridge remains unchanged. A CPU integration check exercises
the actual inherited cosine loss and bridge, selected-layer gradients and future
mask. This is not proof of native GPU parity, teacher extraction or control.

Before admitting a new2000-update pilot, run H8 first16-update replay against its
saved v7 prefix, and an independent H17 smoke with native C0 parity, teacher-only
loss inputs, video/reader/action gradients, finite losses and exact checkpoint
restoration/inference. Measure cost/VRAM. No GPU smoke or training is run yet.

Only if those checks and measured cost pass, train one H17 seed to the fixed2000
endpoint with validation0/1000/2000; reuse the same40 exposed development cases.
This does not select checkpoints using v3 final or the reserved140-case protocol.
Compare all paired gains/losses, clean retention, OOD categories, cost and the
additional video-gradient depth reached by the later teacher loss. No universal
robustness or single-loss causal claim follows from a small seed0 comparison.

The original motion-blur family remains absent from this fixed development
list; do not add cases after observing outcomes. New simulation-state rerendering
is not currently supported by verified training inputs: the declared8D robot
state and10 inspected parquet schemas do not provide full object/world states.
Evidence:../v9/evidence/followup_data_capability.json. Do not invent those states.
