"""Independent CPU reading of terminal allocation and full declared read-only GPU scope."""
import json
import os
from pathlib import Path
import subprocess
from v33.common import ROOT, now, sha, write

BASE = Path(__file__).resolve().parent


def main():
    result = json.loads((BASE / 'probe_completed.json').read_text())
    plan = json.loads((BASE / 'plan.json').read_text())
    assert result['plan_sha256'] == plan['identity_sha256']
    job = str(result['GPU_job'])
    raw = subprocess.check_output(['sacct','-X','-n','-P','-j',job,
                                  '--format=JobIDRaw,State,ExitCode,ElapsedRaw'],text=True)
    records = [line.split('|') for line in raw.splitlines() if line.split('|')[0] == job]
    assert len(records)==1 and records[0][1:3]==['COMPLETED','0:0'],raw
    rows=result['training_gradient_rows'];labels=result['CPU_GPU_precision_rows'];val=result['heldout_readouts']
    assert [r['index'] for r in rows]==plan['train_indices']
    assert [r['index'] for r in val]==plan['validation_indices']
    assert len(labels)==40 and [r['index'] for r in labels]==list(range(40))
    assert all(r['max_abs']<=plan['CPU_GPU_max_abs_tolerance'] and r['TV']<=plan['CPU_GPU_TV_tolerance']
               and r['RNG_and_precision_flags_unchanged'] for r in labels)
    for row in rows:
        assert row['action_native_exact'] and row['RNG_native_exact']
        assert row['attention_loss_to_actual_action_H17_gradient']>0
        assert row['semantic_gradient']['video']>0 and row['semantic_gradient']['action_and_readers']>0
    assert result['fixed_attention_weight_same_as_uniform_control']==plan['fixed_attention_weight']
    assert result['trainable_policy_tensor_count']==340
    assert result['trainable_fingerprint_before']==result['trainable_fingerprint_after']
    assert result['native_sampler_exact_teacher_forbidden'] and result['teacher_object_absent_from_runtime_inference']
    assert result['new_optimizer_updates']==0 and result['new_rollouts']==0
    assert result['additional_CSA_teacher_cost']['all_parameters_frozen']
    write(BASE/'probe_verified.json',dict(status='completed',utc=now(),GPU_job=job,
        CPU_job=os.environ['SLURM_JOB_ID'],allocated_GPU_seconds=int(records[0][3]),
        plan_sha256=plan['identity_sha256'],result_sha256=sha(BASE/'probe_completed.json'),
        CPU_GPU_labels=40,train_gradient_windows=16,heldout_windows=20,
        all340_trainable_parameters_unchanged=True,native_sampler_without_teachers=True,
        fixed_coefficient=True,new_optimizer_updates=0,new_rollouts=0,
        optimizer_and_checkpoint_restore_qualification='not run',policy_training_admitted=False))
    print('Verified real terminalGPU:40label precision,16 native gradients,20heldout and teacher-free sampling; no updates/rollouts.')


if __name__=='__main__':main()
