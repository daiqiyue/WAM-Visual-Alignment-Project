# One fixed alignment-weight comparison

Status (2026-11-24T13:16:46.901130+00:00):60validcases retained,80OODremain. Zero-policyGPU7283401 COMPLETED449s,16/16canonical resets exact acrossdefault/fixedhash;scene31arrays+XML/GLsame,no rootcause established. RecoveryGPU7284009 PENDING onqualified01218;controller7284010+supervisor7284011 RUNNING,preserve original strictgates/RNG+83 science sources. Actual wrappers separately hashed;no newtraining or valid-case rerun. [Live state](STATUS.md) · [Diagnostic and real recovery](renderer_reset_diagnosis_7282829/README.md).

This is the single conditional comparison preregistered in
[the original contract](../native_kv_alignment_followup/weight_scale_preview/conditional_followup.json).
Only the fixed auxiliary weight changes from 0.001 to 0.01. The justification is
all 90 clean-only gradient measurements (30 windows at three saved checkpoints),
not selection of favorable OOD cases. The first 20 exposed OOD cases had already
been inspected when that contract was written; this is not an unseen test.

The shared v184 10k weights **and complete AdamW**, native 784-token interface,
original action DiT, 5,000 retained updates, ordered clean LIBERO-10 windows and
noise, frozen current/past V-JEPA2 teacher, layers, optimizer and learning rate
remain fixed. The released C0 saw libero_all. Trainable components remain video
LoRA, bridges and action Q/V LoRA (8,160,256 parameters); this is not training a
full action head from scratch. No action innovation weighting or augmentation.

The previously verified numerical training, qualification, cold-resume, teacher
and checkpoint code is copied byte for byte into this isolated package. CPU
admission checks source equivalence and the same 308 training episodes / 4,880
windows, plus actual-update and save/restore fixtures at weight 0.01. The real
GPU qualification is still mandatory: two arms, 16 retained updates each, cold
restore and exact 17-update native prefix. The candidate retains those 16 steps
and completes 2,500 + 2,500 total new steps across two real Slurm allocations.
The zero-loss prefix is an equivalence check, not a new full-budget control seed.

All old checkpoints and results are read-only. New model/video assets go to the
separate Shared namespace `assets/cosmos_visual_alignment/native_kv_weight_followup`;
new source and logs stay here. The 400,000,000,000-byte whole-team cap remains.
Admission retains a 700 MB total own checkpoint/video reservation plus 512 MB for
other in-flight work. Unused previous-trial reserve is released only after its
actual complete evaluation/report; its existing bytes stay counted in `du`.
Insufficient capacity stops this new launch before any GPU submission and does
not delete old results or bypass the cap.

The fixed 15k endpoint receives 20 clean and 120 already exposed LIBERO-Plus
development cases, exactly matching the old case/protocol/RNG/physical-action
contracts. The original no-added-KV 15k, 0.001 15k and common 10k results are
reused with their original provenance, not rerun or counted as independent seeds.
Real step-limit failures are retained; infrastructure errors remain separate.

Run CPU preparation first:

```bash
sbatch --parsable alignment/native_kv_weight_followup/PREPARE_CPU.sbatch prepare
```

After its success, the separate `LAUNCH_CPU.sbatch` may be submitted with
`afterok` dependencies on that preparation and the **previous full-result report**.
It independently checks actual full completion and capacity before submitting
the qualification → CPU audit → segmented 5k → CPU state audits → learning
curves → fixed development → result-report chain. It refuses duplicate submission.

`prepared.json` means only CPU preparation. `admission.json` means admission,
not training. `training_verified.json` and `final_state_verified.json` certify
actual training/checkpoint completion. `results_review/LATEST.json` is written
only after all 140 candidate rollouts and paired controls are checked. Missing
measurements stay missing; loss reduction is not OOD improvement.
