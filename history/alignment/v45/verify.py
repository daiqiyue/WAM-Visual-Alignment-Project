"""Independent CPU checks of actual qualification weights, logs and provenance."""
from argparse import ArgumentParser
import json
import os
import subprocess
import torch
from v6.checkpoint import source_identity
from v34.verify_training import same_values
from v33.common import sha, write, now
from .runtime import BASE, plan
from .train import location


def main():
    parser = ArgumentParser(); parser.add_argument('--arm', choices=['zero', 'motion'], required=True)
    parser.add_argument('--stage', choices=['smoke16', 'smallfit512'], required=True)
    args = parser.parse_args(); identity = plan(); torch.set_num_threads(1)
    out = location(args.arm, args.stage)
    status = json.loads((out / 'status.json').read_text())
    assert status['status'] == 'completed' and status['resume_test']['passed']
    assert status['inference_test']['exact_repeat'] and status['inference_test']['routing'] == list(range(8)) * 4
    assert json.loads((out / 'label_free_inference.json').read_text())['teacher_and_loss_weights_not_called']
    assert json.loads((out / 'all_state_restore.json').read_text())['optimizer_RNG_nextupdate_exact']
    endpoint = json.loads((out / 'locked_endpoint.json').read_text()); assert sha(endpoint['checkpoint']) == endpoint['sha256']
    checkpoint = torch.load(endpoint['checkpoint'], map_location='cpu', weights_only=False)
    latest = torch.load(out / 'latest.pt', map_location='cpu', weights_only=False)
    for field in ['parameters', 'optimizer', 'rng', 'coverage', 'initialization', 'sources']:
        assert same_values(checkpoint[field], latest[field]), field
    target = 16 if args.stage == 'smoke16' else 512
    assert checkpoint['step'] == target and checkpoint['sources'] == source_identity()
    assert checkpoint['initialization']['initial_action_and_bridge_sha256'] == identity['initial_action_and_bridge_sha256']
    assert len(checkpoint['parameters']) == 340
    assert all(torch.isfinite(p).all() for p in checkpoint['parameters'].values())
    assert all(group['lr'] == 1e-5 for group in checkpoint['optimizer']['param_groups'])
    rows = [json.loads(line) for line in (out / 'updates.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows] == list(range(1, target + 1))
    assert rows[0]['diagnostics']['action_H17_gradient_norm'] > 0
    assert rows[0]['diagnostics']['alignment_H17_gradient_norm'] > 0
    assert rows[0]['diagnostics']['teacher_future_and_weights_loss_only']
    for row in rows:
        assert row['weighting']['new_RNG_draws'] == 0
        if args.arm == 'motion':
            assert row['weighting']['wrist_uniform']
            assert abs(row['weighting']['external_mean'] - 1) < 1e-5
    if args.arm == 'zero' and args.stage == 'smoke16':
        assert json.loads((out / 'uniform_prefix_exact.json').read_text())['passed']
    raw = subprocess.check_output(['sacct', '-j', status['job_id'], '-n', '-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=45)
    accounting = next(line.split('|') for line in raw.splitlines() if line.split('|')[0] == status['job_id'])
    assert accounting[1:3] == ['COMPLETED', '0:0']
    value = dict(status='completed', utc=now(), arm=args.arm, stage=args.stage, updates=target,
        GPU_job=status['job_id'], CPU_job=os.environ['SLURM_JOB_ID'], allocated_GPU_seconds=int(accounting[3]),
        plan_sha256=identity['identity_sha256'], checkpoint=endpoint['checkpoint'], checkpoint_sha256=endpoint['sha256'],
        all340_parameters_optimizer_RNG_nextupdate_verified=True, teacher_and_loss_weights_not_called_in_inference=True,
        native_four_step_eight_depth_sampler_exact=True, training_data='clean LIBERO10 only', new_rollouts=0,
        main_training_not_admitted=True)
    write(BASE / f'{args.arm}_{args.stage}_verified.json', value)


if __name__ == '__main__':
    main()
