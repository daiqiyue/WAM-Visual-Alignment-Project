"""Independent CPU verification of real qualification and Slurm completion."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess
import torch
from v6.checkpoint import source_identity
from v34.verify_training import same_values
from .common import ARMS, BASE, plan, location, now, sha, write


def main():
    parser = ArgumentParser()
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--stage', choices=['smoke16', 'smallfit512'], required=True)
    args = parser.parse_args()
    identity = plan()
    torch.set_num_threads(1)
    out = location(args.arm, args.stage)
    status = json.loads((out / 'status.json').read_text())
    assert status['status'] == 'completed'
    assert status['resume_test']['passed'] and status['inference_test']['exact_repeat']
    assert status['inference_test']['routing'] == list(range(8)) * 4
    assert json.loads((out / 'all_state_restore.json').read_text())['optimizer_RNG_nextupdate_exact']
    deployment = json.loads((out / 'label_free_inference.json').read_text())
    assert deployment['teacher_absent_from_runtime'] and deployment['loss_projector_absent_from_model']
    assert deployment['geometry_calibration_absent_during_inference']
    endpoint = json.loads((out / 'locked_endpoint.json').read_text())
    assert sha(endpoint['checkpoint']) == endpoint['sha256']
    a = torch.load(endpoint['checkpoint'], map_location='cpu', weights_only=False)
    b = torch.load(out / 'latest.pt', map_location='cpu', weights_only=False)
    for field in ['parameters', 'optimizer', 'rng', 'coverage', 'initialization', 'sources']:
        assert same_values(a[field], b[field]), field
    target = 16 if args.stage == 'smoke16' else 512
    assert a['step'] == target and a['sources'] == source_identity() and len(a['parameters']) == 340
    assert all(torch.isfinite(v).all() for v in a['parameters'].values())
    assert a['initialization']['initial_action_and_bridge_sha256'] == identity['initial_action_and_bridge_sha256']
    assert a['initialization']['v60_arm'] == args.arm
    assert a['initialization']['v60_attention_weight'] == identity['attention_weight']
    assert all(g['lr'] == 1e-5 for g in a['optimizer']['param_groups'])
    rows = [json.loads(s) for s in (out / 'updates.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows] == list(range(1, target + 1))
    checks = rows[0]['diagnostics']
    for name in ['action_H17_gradient_norm', 'alignment_H17_gradient_norm',
                 'weighted_alignment_video_LoRA_gradient_norm']:
        assert checks[name] > 0
    if args.arm != 'point_control':
        for name in ['weighted_attention_H17_gradient_norm',
                     'weighted_attention_video_LoRA_gradient_norm', 'weighted_attention_action_gradient_norm']:
            assert checks[name] > 0
        assert checks['point_alignment_action_gradient_norm'] == 0
        assert all(r['attention_weight'] == identity['attention_weight'] for r in rows)
        assert all(r['attention_contract']['state_prefix_tokens'] == 1 and
                   r['attention_contract']['query_index'] == 3 and
                   r['attention_contract']['keys'] == 784 for r in rows)
    else:
        if args.stage == 'smoke16':
            assert json.loads((out / 'cached_control_prefix_exact.json').read_text())['passed']
    cost = json.loads((out / 'teacher_training_cost.json').read_text())
    assert cost['feature_disk_writes'] == 0 and cost['RAM_cache_entries'] <= 64
    assert cost['actual_encoded_images'] == 0 and cost['no_live_teacher_model']
    assert cost['cached_payload_RGB_identity_shape_dtype_validations'] > 0
    raw = subprocess.check_output(['sacct', '-j', str(status['job_id']), '-n', '-P',
                                   '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=45)
    accounting = next(line.split('|') for line in raw.splitlines() if line.split('|')[0] == str(status['job_id']))
    assert accounting[1:3] == ['COMPLETED', '0:0']
    result = dict(status='completed', utc=now(), arm=args.arm, stage=args.stage,
                  updates=target, GPU_job=str(status['job_id']), CPU_job=os.environ['SLURM_JOB_ID'],
                  allocated_GPU_seconds=int(accounting[3]), plan_sha256=identity['identity_sha256'],
                  checkpoint=endpoint['checkpoint'], checkpoint_sha256=endpoint['sha256'],
                  checkpoint_bytes=Path(endpoint['checkpoint']).stat().st_size,
                  all340_parameters_optimizer_RNG_nextupdate_exact=True,
                  native_sampler_exact_teacher_loss_only=True,
                  attention_objective_reaches_action_and_video=args.arm != 'point_control',
                  teacher_training_cost=cost, new_rollouts=0, main_training_not_admitted=True)
    write(BASE / f'{args.arm}_{args.stage}_verified.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'teacher_training_cost'}))


if __name__ == '__main__':
    main()
