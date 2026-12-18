"""CPU audit of the successful repair and immutable failed-attempt endpoint."""
from pathlib import Path
import json
import os
import subprocess
import torch
from v34.verify_training import same_values
from v6.checkpoint import source_identity
from v44.common import BASE, now, sha, write
from v44.entry_v2 import execution_plan
from v44.restore_contract_v2 import location


def main():
    execution=execution_plan();torch.set_num_threads(1)
    folder=location('zero','smoke16');failed=BASE/'outputs/zero_smoke16_attempt0/warm_theia/seed0'
    status=json.loads((folder/'status.json').read_text());assert status['status']=='completed' and status['updates_completed']==16
    assert status['resume_test']['parameter_max_abs_difference']==0 and status['inference_test']['exact_repeat']
    assert status['inference_test']['routing']==list(range(8))*4
    assert json.loads((folder/'all_state_restore.json').read_text())['optimizer_RNG_losses_exact']
    assert json.loads((folder/'prefix_exact.json').read_text())['passed']
    assert json.loads((folder/'inference_no_label_teacher.json').read_text())['teacher_never_called']
    events=[json.loads(line) for line in (folder/'checkpoint_restore_events.jsonl').read_text().splitlines()]
    assert len(events)==2 and all(r['phase']=='internal_endpoint_test' and r['step']==16 for r in events)
    assert not (folder/'resume_origin.json').exists()
    locked=folder/'step_00016_locked.pt'
    payloads=[torch.load(p,map_location='cpu',weights_only=False) for p in [locked,folder/'latest.pt',failed/'latest.pt']]
    assert all(s['step']==16 and s['sources']==source_identity() for s in payloads)
    fields=['parameters','optimizer','rng','coverage','initialization','sources']
    for field in fields:
        assert same_values(payloads[0][field],payloads[1][field]),field
        assert same_values(payloads[0][field],payloads[2][field]),('original failed attempt',field)
    assert all(torch.isfinite(p).all() for p in payloads[0]['parameters'].values())
    oldrows=[json.loads(line) for line in (failed/'updates.jsonl').read_text().splitlines()]
    newrows=[json.loads(line) for line in (folder/'updates.jsonl').read_text().splitlines()]
    assert len(oldrows)==len(newrows)==16
    for a,b in zip(oldrows,newrows):
        for field in ['sample','action_loss','alignment_loss','video_loss','grad_norm','delta_loss']:
            assert a[field]==b[field],field
    job=str(status['job_id'])
    raw=subprocess.check_output(['sacct','-j',job,'-n','-P','--format=JobIDRaw,State,ExitCode,ElapsedRaw'],text=True,timeout=45)
    primary=next(line.split('|') for line in raw.splitlines() if line.split('|')[0]==job)
    assert primary[1:3]==['COMPLETED','0:0']
    endpoint=json.loads((folder/'locked_endpoint.json').read_text());assert endpoint['sha256']==sha(locked)
    write(BASE/'zero16_v2_independent_verified.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        GPU_job=job,allocated_GPU_seconds=int(primary[3]),execution_plan_sha256=execution['identity_sha256'],
        checkpoint=str(locked),checkpoint_sha256=endpoint['sha256'],trainable_tensors=len(payloads[0]['parameters']),
        full_state_exact_with_failed_attempt=True,compared_fields=fields,first16_update_math_unchanged=True,
        two_actual_endpoint_restores=True,no_future_teacher_in_native_inference=True,
        positive_delta_and512_qualification_still_required=True,new_rollouts=0))


if __name__=='__main__':main()
