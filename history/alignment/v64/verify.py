"""Independent CPU verification of completed real16 updates and full restoration."""
import json
import os
from pathlib import Path
import subprocess
import torch
from v6.checkpoint import source_identity
from v34.verify_training import same_values
from .common import BASE, location, now, plan, sha, write


def main():
    identity = plan()
    torch.set_num_threads(1)
    out = location()
    status = json.loads((out / 'status.json').read_text())
    assert status['status'] == 'completed' and status['updates_completed'] == 16
    assert status['resume_test']['passed'] and status['inference_test']['exact_repeat']
    assert status['inference_test']['routing'] == list(range(8)) * 4
    assert json.loads((out / 'all_state_restore.json').read_text())['optimizer_RNG_nextupdate_exact']
    deployment = json.loads((out / 'label_free_inference.json').read_text())
    assert deployment['Theia_and_CSA_teachers_absent'] and deployment['loss_projector_absent']
    endpoint = json.loads((out / 'locked_endpoint.json').read_text())
    assert sha(endpoint['checkpoint']) == endpoint['sha256']
    a = torch.load(endpoint['checkpoint'], map_location='cpu', weights_only=False)
    b = torch.load(out / 'latest.pt', map_location='cpu', weights_only=False)
    for field in ['parameters', 'optimizer', 'rng', 'coverage', 'initialization', 'sources']:
        assert same_values(a[field], b[field]), field
    assert a['step'] == 16 and a['sources'] == source_identity() and len(a['parameters']) == 340
    assert all(torch.isfinite(v).all() for v in a['parameters'].values())
    assert a['initialization']['initial_action_and_bridge_sha256'] == identity['initial_action_and_bridge_sha256']
    assert a['initialization']['v64_arm'] == 'csa_attention'
    assert all(g['lr'] == 1e-5 for g in a['optimizer']['param_groups'])
    rows = [json.loads(line) for line in (out / 'updates.jsonl').read_text().splitlines()]
    assert [row['step'] for row in rows] == list(range(1, 17))
    checks = rows[0]['diagnostics']
    for name in ['action_H17_gradient_norm', 'alignment_H17_gradient_norm',
                 'weighted_alignment_video_LoRA_gradient_norm',
                 'weighted_attention_H17_gradient_norm', 'weighted_attention_video_LoRA_gradient_norm',
                 'weighted_attention_action_gradient_norm']:
        assert checks[name] > 0, name
    assert checks['point_alignment_action_gradient_norm'] == 0
    assert all(row['attention_weight'] == identity['attention_weight'] for row in rows)
    assert all(row['attention_contract']['state_prefix_tokens'] == 1 and
               row['attention_contract']['query_index'] == 3 and
               row['attention_contract']['keys'] == 784 for row in rows)
    cost = json.loads((out / 'teacher_training_cost.json').read_text())
    assert cost['feature_disk_writes'] == 0 and cost['CSA']['all_parameters_frozen']
    assert cost['CSA']['RAM_cache_entries'] <= 64 and cost['Theia']['RAM_cache_entries'] <= 64
    raw = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', str(status['job_id']),
        '-o', 'JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=45)
    terminal = next(line.split('|') for line in raw.splitlines() if line.split('|')[0] == str(status['job_id']))
    assert terminal[1:3] == ['COMPLETED', '0:0'], raw
    write(BASE / 'qualification_verified.json', dict(status='completed', utc=now(),
        GPU_job=status['job_id'], CPU_job=os.environ['SLURM_JOB_ID'],
        allocated_GPU_seconds=int(terminal[3]), plan_sha256=identity['identity_sha256'],
        checkpoint=endpoint['checkpoint'], checkpoint_sha256=endpoint['sha256'],
        all340_parameters_optimizer_RNG_nextupdate_exact=True,
        attention_gradient_reaches_actual_video_and_actor=True,
        native_sampler_without_Theia_CSA_and_loss_projector=True,
        teacher_cost=cost, new_optimizer_updates=16, new_rollouts=0,
        main_training_admitted=False))
    print('PASS real16 updates, all340/optimizer/RNG/nextupdate, gradients and teacher-free native sampler')


if __name__ == '__main__':
    main()
