"""Independent actual-update, data coverage, full-state and source endpoint audit."""
from argparse import ArgumentParser
import json
import math
import os
from pathlib import Path
import torch
from v6.checkpoint import source_identity
from v6.data import Windows
from v33.common import SHARED, now, sha, write
from v34.verify_training import same_values
from .train import BASE, ARMS, MODES, location, plan


def main():
    parser = ArgumentParser()
    parser.add_argument('--arm', required=True, choices=ARMS)
    parser.add_argument('--target', required=True, type=int, choices=[20016, 30000, 40000, 50000])
    args = parser.parse_args(); torch.set_num_threads(1)
    identity = plan(); out = location(args.arm, args.target)
    start = 20000 if args.target == 20016 else args.target - 10000
    status = json.loads((out / 'status.json').read_text())
    assert status['status'] == 'completed' and status['updates_completed'] == args.target
    assert status['resume_test']['passed'] and status['resume_test']['parameter_max_abs_difference'] == 0
    assert status['inference_test']['exact_repeat'] and status['inference_test']['routing'] == list(range(8)) * 4
    assert json.loads((out / 'all_state_restore.json').read_text())['passed']
    assert json.loads((out / 'inference_no_label_teacher.json').read_text())['label_targets_never_called']
    origin = json.loads((out / 'resume_origin.json').read_text())
    assert origin['step'] == start and origin['source_validation_exact'] and origin['initialization_unchanged']
    assert sha(origin['checkpoint']) == origin['sha256']
    locked = out / f'step_{args.target:05d}_locked.pt'
    assert locked.resolve().is_relative_to(SHARED) and locked.stat().st_ino == (out / 'latest.pt').stat().st_ino
    selected = torch.load(locked, map_location='cpu', weights_only=False)
    latest = torch.load(out / 'latest.pt', map_location='cpu', weights_only=False)
    assert selected['step'] == latest['step'] == args.target
    for key in ['parameters', 'optimizer', 'rng', 'coverage', 'initialization', 'sources']:
        assert same_values(selected[key], latest[key]), key
    assert selected['sources'] == source_identity()
    original = json.loads((BASE / f'{args.arm}_admission.json').read_text())
    assert selected['initialization'] == original['original_initialization']
    assert selected['initialization']['initial_action_and_bridge_sha256'] == identity['initial_action_and_bridge_sha256']
    assert selected['initialization']['mode'] == MODES[args.arm]
    assert len(selected['parameters']) == (529 if args.arm == 'full_head_theia' else 525)
    assert all(torch.isfinite(v).all() for v in selected['parameters'].values())
    assert [g['lr'] for g in selected['optimizer']['param_groups']] == [1e-4, 1e-5]
    rows = [json.loads(x) for x in (out / 'updates.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows] == list(range(start + 1, args.target + 1))
    data, validation = Windows('train'), Windows('validation')
    train_ids = {e['episode_index'] for e in data.episodes}; val_ids = {e['episode_index'] for e in validation.episodes}
    assert len(train_ids) == 308 and len(val_ids) == 71 and not train_ids & val_ids
    windows = set()
    for index in range(args.target):
        spec = data.spec(index); sample = f"episode{spec['episode_index']}:frame{spec['frame']}"; windows.add(sample)
        if index >= start:
            row = rows[index - start]
            assert row['sample'] == sample and row['episode_index'] in train_ids and row['task_index'] == spec['task_index']
            assert row['alignment_weight'] == (.1 if args.arm == 'full_head_theia' else 0.)
            assert all(math.isfinite(row[k]) for k in ['action_loss', 'alignment_loss', 'grad_norm'])
            if args.arm == 'scratch_baseline':
                assert row['alignment_loss'] == 0
    assert set(selected['coverage']['windows']) == windows
    assert set(selected['coverage']['episodes']) == train_ids
    assert selected['coverage']['unique_windows'] == len(windows)
    expected_samples = []
    for index in range(142):
        spec = validation.spec(index); expected_samples.append(f"episode{spec['episode_index']}:frame{spec['frame']}")
    points = []
    for path in sorted(out.glob('validation_*.json')):
        value = json.loads(path.read_text())
        assert value['windows'] == 142 and value['episodes'] == 71
        assert [r['sample'] for r in value['samples']] == expected_samples
        assert abs(sum(r['action_loss'] for r in value['samples']) / 142 - value['mean_action_loss']) < 1e-12
        if args.arm == 'full_head_theia':
            assert abs(sum(r['alignment_loss'] for r in value['samples']) / 142 - value['mean_alignment_loss']) < 1e-12
        points.append(dict(step=int(path.stem.split('_')[-1]), action_FM=value['mean_action_loss'],
            auxiliary_cosine_loss=value.get('mean_alignment_loss')))
    expected_steps = {start, args.target, *range((start // 2500 + 1) * 2500, args.target, 2500)}
    assert {p['step'] for p in points} == expected_steps
    if start == 20000 and args.target != 20016:
        assert json.loads((out / 'qualification_prefix_exact.json').read_text())['passed']
    assert sha(locked) == json.loads((out / 'locked_endpoint.json').read_text())['sha256']
    write(BASE / f'{args.arm}_{args.target}_verified.json', dict(status='completed', utc=now(), arm=args.arm,
        start=start, target=args.target, segment_logged_updates=len(rows), training_plan_sha256=identity['identity_sha256'],
        checkpoint=str(locked), checkpoint_sha256=sha(locked), checkpoint_bytes=locked.stat().st_size,
        train_episodes=308, train_windows=len(windows), validation_episodes=71, validation_windows=142,
        validation_points=points, optimizer_RNG_parameters_exact=True, native_sampler_exact=True,
        initialization_unchanged=True, inference_never_calls_label_teacher=True,
        training_job=status['job_id'], CPU_job=os.environ['SLURM_JOB_ID'], new_rollouts=0))


if __name__ == '__main__':
    main()
