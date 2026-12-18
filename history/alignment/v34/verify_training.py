"""Independently verify recorded clean-data updates and fixed endpoint state."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
import torch

from v6.data import Windows
from v6.checkpoint import source_identity
from .common import BASE, load_plan, now, sha, write
from .execution import output_path, read_status, segment_rows, segment_sources

ARMS = ['baseline', 'patch', 'relation', 'cross_view', 'temporal_stage', 'weighted']


def complete_lines(path):
    raw = Path(path).read_bytes()
    content = raw.rpartition(b'\n')[0]
    return [json.loads(line) for line in content.splitlines() if line.strip()]


def same_values(first, second):
    if isinstance(first, torch.Tensor):
        return isinstance(second, torch.Tensor) and first.dtype == second.dtype and torch.equal(first, second)
    if isinstance(first, np.ndarray):
        return isinstance(second, np.ndarray) and first.dtype == second.dtype and np.array_equal(first, second)
    if isinstance(first, dict):
        return isinstance(second, dict) and first.keys() == second.keys() and all(same_values(first[key], second[key]) for key in first)
    if isinstance(first, (list, tuple)):
        return type(first) is type(second) and len(first) == len(second) and all(same_values(a, b) for a, b in zip(first, second))
    return first == second


def verify(arm, partial=False):
    plan = load_plan('training_plan.json')
    train, validation = Windows('train'), Windows('validation')
    episodes = {episode['episode_index']: episode for episode in train.episodes}
    validation_episodes = {episode['episode_index'] for episode in validation.episodes}
    assert len(episodes) == 308 and len(validation_episodes) == 71
    assert not set(episodes) & validation_episodes
    rows = []
    if arm != 'weighted':
        rows = complete_lines(plan['historical_training_logs'][arm])
        assert len(rows) == 2000
    mode = 'warm_baseline' if arm == 'baseline' else 'warm_theia'
    segment_states = []
    validation_points = []
    expected_validation = []
    for index in range(142):
        spec = validation.spec(index)
        expected_validation.append(f"episode{spec['episode_index']}:frame{spec['frame']}")
    for stop in [5000, 10000, 15000, 20000]:
        output = output_path(arm, stop)
        status_path = output / 'status.json'
        if not status_path.exists():
            assert partial, ('Missing required segment', arm, stop)
            rows.extend(segment_rows(arm, stop))
            continue
        status = read_status(status_path)
        segment_states.append(dict(stop=stop, status=status['status'], updates=status.get('updates_completed')))
        if not partial:
            assert status['status'] == 'completed' and status['updates_completed'] == stop
            assert status['resume_test']['passed'] and status['resume_test']['parameter_max_abs_difference'] == 0
            assert status['inference_test']['exact_repeat']
            assert json.loads((output / 'all_loss_restore.json').read_text())['passed']
        rows.extend(segment_rows(arm, stop))
        paths = [path for directory, maximum in segment_sources(arm, stop)
                 for path in sorted(directory.glob('validation_*.json'))
                 if int(path.stem.split('_')[-1]) <= maximum]
        for path in paths:
            measured = json.loads(path.read_text())
            assert measured['windows'] == 142 and measured['episodes'] == 71
            assert [sample['sample'] for sample in measured['samples']] == expected_validation
            for key in ['action_loss', 'alignment_loss', 'auxiliary_loss']:
                if 'mean_' + key in measured:
                    values = [sample[key] for sample in measured['samples']]
                    assert np.isfinite(values).all()
                    assert abs(float(np.mean(values)) - measured['mean_' + key]) < 1e-12
            validation_points.append(str(path.relative_to(BASE)))
    assert [row['step'] for row in rows] == list(range(1, len(rows) + 1))
    if not partial:
        assert len(rows) == 20000
    windows = set()
    used_episodes = set()
    for row in rows:
        spec = train.spec(row['step'] - 1)
        assert row['episode_index'] == spec['episode_index']
        assert row['task_index'] == spec['task_index']
        key = f"episode{spec['episode_index']}:frame{spec['frame']}"
        assert row['sample'] == key
        assert np.isfinite(row['action_loss']) and np.isfinite(row['grad_norm'])
        complete_future = spec['frame'] + 8 < episodes[spec['episode_index']]['length']
        assert (row['video_loss'] is not None) == complete_future
        assert row['video_loss'] is None or np.isfinite(row['video_loss'])
        windows.add(key)
        used_episodes.add(spec['episode_index'])
    checkpoint_checks = None
    if not partial:
        torch.set_num_threads(1)
        output = output_path(arm, 20000)
        checkpoint = output / 'step_20000_locked.pt'
        selected = torch.load(checkpoint, map_location='cpu', weights_only=False)
        latest = torch.load(output / 'latest.pt', map_location='cpu', weights_only=False)
        assert selected['step'] == latest['step'] == 20000
        assert selected['sources'] == source_identity()
        assert selected['initialization'] == json.loads((output / 'initialization.json').read_text())
        for key in ['parameters', 'optimizer', 'rng', 'coverage', 'initialization', 'sources']:
            assert same_values(selected[key], latest[key]), ('Selected checkpoint differs from restore-tested state', arm, key)
        assert all(torch.isfinite(value).all() for value in selected['parameters'].values())
        assert set(selected['coverage']['windows']) == windows
        assert set(selected['coverage']['episodes']) == used_episodes
        reference_path = Path(plan['historical_checkpoints']['baseline']['checkpoint']).with_name('initialization.json')
        reference = json.loads(reference_path.read_text())
        assert selected['initialization']['C0'] == reference['C0']
        assert selected['initialization']['initial_action_and_bridge_sha256'] == reference['initial_action_and_bridge_sha256']
        checkpoint_checks = dict(path=str(checkpoint), sha256=sha(checkpoint), selected_equals_restore_tested_latest=True,
            trainable_parameters_finite=True, independent_common_C0=True, parameter_tensors=len(selected['parameters']))
    result = dict(utc=now(), status='verified_partial' if partial else 'completed', arm=arm,
        plan_sha256=plan['identity_sha256'], actual_logged_updates=len(rows), required_updates=20000,
        actual_episodes=len(used_episodes), actual_windows=len(windows), train_validation_overlap=[],
        exact_sampler_match=True, invalid_video_future_mask_checked=True, validation_points=validation_points,
        validation_windows=142, validation_episodes=71, segments=segment_states, checkpoint=checkpoint_checks)
    destination = BASE / 'verification' / (arm + ('_partial.json' if partial else '_completed.json'))
    write(destination, result)
    return result


def main():
    parser = ArgumentParser()
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    result = verify(args.arm, args.partial)
    print(json.dumps({key: value for key, value in result.items() if key not in ['validation_points', 'segments']}))


if __name__ == '__main__':
    main()
