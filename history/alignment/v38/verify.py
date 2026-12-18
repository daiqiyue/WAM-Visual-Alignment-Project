"""CPU audit of actual scratch-head segment updates and locked endpoints."""
from argparse import ArgumentParser
import json
import math
from pathlib import Path
import torch

from v6.data import Windows
from v6.checkpoint import source_identity
from v33.common import now, sha, write
from v34.verify_training import same_values
from .train import BASE, location, read_plan


def main():
    parser = ArgumentParser()
    parser.add_argument('--target', type=int, choices=[516, 5000, 10000, 15000, 20000], required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    plan = read_plan()
    output = location(args.target, args.target == 516)
    status = json.loads((output / 'status.json').read_text())
    assert status['status'] == 'completed' and status['updates_completed'] == args.target
    assert status['resume_test']['passed'] and status['resume_test']['parameter_max_abs_difference'] == 0
    assert status['inference_test']['exact_repeat']
    assert status['inference_test']['routing'] == list(range(8)) * 4
    assert json.loads((output / 'all_state_restore.json').read_text())['passed']
    start = 500 if args.target in [516, 5000] else args.target - 5000
    origin = json.loads((output / 'resume_origin.json').read_text())
    assert origin['step'] == start and origin['v38_plan_sha256'] == plan['identity_sha256']
    rows = [json.loads(line) for line in (output / 'updates.jsonl').read_text().splitlines()]
    assert [row['step'] for row in rows] == list(range(start + 1, args.target + 1))
    training, validation = Windows('train'), Windows('validation')
    train_ids = {e['episode_index'] for e in training.episodes}
    val_ids = {e['episode_index'] for e in validation.episodes}
    assert len(train_ids) == 308 and len(val_ids) == 71 and not train_ids & val_ids
    for row in rows:
        spec = training.spec(row['step'] - 1)
        assert row['sample'] == f"episode{spec['episode_index']}:frame{spec['frame']}"
        assert row['task_index'] == spec['task_index']
        assert row['episode_index'] in train_ids
        assert math.isfinite(row['action_loss']) and math.isfinite(row['grad_norm'])
        assert math.isfinite(row['alignment_loss']) and row['alignment_loss'] >= 0
        assert row['alignment_weight'] == .1
    locked = output / f'step_{args.target:05d}_locked.pt'
    selected = torch.load(locked, map_location='cpu', weights_only=False)
    latest = torch.load(output / 'latest.pt', map_location='cpu', weights_only=False)
    assert selected['step'] == latest['step'] == args.target
    for key in ['parameters', 'optimizer', 'rng', 'coverage', 'initialization', 'sources']:
        assert same_values(selected[key], latest[key]), key
    assert selected['sources'] == source_identity()
    assert selected['initialization'] == json.loads((output / 'initialization.json').read_text())
    assert selected['initialization'] == json.loads((BASE / 'checkpoint_audit.json').read_text())['original_initialization']
    assert all(torch.isfinite(value).all() for value in selected['parameters'].values())
    assert [g['lr'] for g in selected['optimizer']['param_groups']] == [1e-4, 1e-5]
    assert set(selected['coverage']['episodes']) == train_ids
    expected_windows = set()
    for index in range(args.target):
        spec = training.spec(index)
        expected_windows.add(f"episode{spec['episode_index']}:frame{spec['frame']}")
    assert set(selected['coverage']['windows']) == expected_windows
    assert selected['coverage']['unique_windows'] == len(expected_windows)
    expected_samples = []
    for index in range(142):
        spec = validation.spec(index)
        expected_samples.append(f"episode{spec['episode_index']}:frame{spec['frame']}")
    points = []
    for path in sorted(output.glob('validation_*.json')):
        metrics = json.loads(path.read_text())
        assert metrics['episodes'] == 71 and metrics['windows'] == 142
        assert [row['sample'] for row in metrics['samples']] == expected_samples
        actual = sum(row['action_loss'] for row in metrics['samples']) / 142
        assert abs(actual - metrics['mean_action_loss']) < 1e-12
        assert all(math.isfinite(row['alignment_loss']) for row in metrics['samples'])
        mean_alignment = sum(row['alignment_loss'] for row in metrics['samples']) / 142
        assert abs(mean_alignment - metrics['mean_alignment_loss']) < 1e-12
        points.append(dict(step=int(path.stem.split('_')[-1]), action_FM_loss=actual, alignment_cosine_loss=mean_alignment, path=str(path)))
    expected_points = set([start, *range((start // 1000 + 1) * 1000, args.target + 1, 1000), args.target])
    if start < args.target // 2 <= args.target:
        expected_points.add(args.target // 2)
    assert {point['step'] for point in points} == expected_points
    assert json.loads((output / 'inference_no_label_teacher.json').read_text())['label_teacher_targets_never_called']
    assert rows[0]['diagnostics']['action_gradient_H8_norm'] > 0
    assert rows[0]['diagnostics']['weighted_alignment_gradient_H8_norm'] > 0
    assert rows[0]['diagnostics']['teacher_requires_grad'] is False
    write(BASE / f'endpoint_{args.target}_verified.json', dict(status='completed', utc=now(),
        target=args.target, segment_logged_updates=len(rows), cumulative_updates=args.target,
        plan_sha256=plan['identity_sha256'], origin=origin,
        checkpoint_sha256=sha(locked), checkpoint=str(locked), checkpoint_bytes=locked.stat().st_size,
        locked_equals_restore_tested_latest=True, original_initialization_unchanged=True,
        optimizer_RNG_next_update_exact=True, physical_inference_repeat_exact=True,
        train_episodes=308, train_windows=selected['coverage']['unique_windows'],
        validation_episodes=71, validation_windows=142, validation=points,
        gradient_checks=rows[0]['diagnostics'], inference_never_calls_label_teacher=True,
        alignment_teacher='frozen Theia CDiV, H8 patch cosine weight0.1', new_rollouts=0, verifier_sha256=sha(__file__)))
    print(json.dumps(dict(status='completed', target=args.target, validation=points)), flush=True)


if __name__ == '__main__':
    main()
