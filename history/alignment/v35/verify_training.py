"""Verify each completed candidate segment and its actual continuation."""
from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
import torch

from v6.checkpoint import source_identity
from v6.data import Windows
from v33.common import ROOT, digest, now, sha, write
from v34.verify_training import same_values

BASE = ROOT / 'alignment/v35'


def output(stop):
    return BASE / 'outputs' / f'projected_full_to{stop:05d}_attempt0/warm_theia/seed0'


def lines(path):
    return [json.loads(line) for line in Path(path).read_bytes().rpartition(b'\n')[0].splitlines()]


def main():
    parser = ArgumentParser()
    parser.add_argument('--stop', type=int, choices=[5000, 10000, 15000, 20000], required=True)
    parser.add_argument('--continuation', action='store_true')
    args = parser.parse_args()
    assert not args.continuation or args.stop < 20000
    suffix = 'continuation' if args.continuation else 'completed'
    destination = BASE / 'verification' / f'{args.stop:05d}_{suffix}.json'
    assert not destination.exists(), destination
    plan = json.loads((BASE / 'training_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for path, expected in plan['sources'].items():
        assert sha(ROOT / path) == expected, path
    out = output(args.stop)
    status = json.loads((out / 'status.json').read_text())
    assert status['status'] == 'completed' and status['updates_completed'] == args.stop
    raw = subprocess.check_output(['sacct', '-j', status['job_id'], '-n', '-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True)
    scheduler = [line.split('|') for line in raw.splitlines() if line.split('|')[0] == status['job_id']]
    assert len(scheduler) == 1 and scheduler[0][1:3] == ['COMPLETED', '0:0'], scheduler
    assert status['resume_test']['passed'] and status['resume_test']['parameter_max_abs_difference'] == 0
    assert status['inference_test']['exact_repeat'] and status['inference_test']['shape'] == [8, 7]
    restore = json.loads((out / 'all_loss_restore.json').read_text())
    assert restore['passed']
    checkpoint = out / f'step_{args.stop:05d}_locked.pt'
    result = dict(utc=now(), status='completed', stop=args.stop, plan_sha256=plan['identity_sha256'],
        checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint),
        scheduler=dict(job=status['job_id'], state=scheduler[0][1], exit_code=scheduler[0][2],
                       elapsed_seconds=int(scheduler[0][3])),
        within_job_restore=True, native_inference_repeat=True, verifier_sha256=sha(__file__))
    if args.continuation:
        next_out = output(args.stop + 5000)
        origin = json.loads((next_out / 'resume_origin.json').read_text())
        assert origin['strict_parameter_optimizer_rng_restore'] and origin['resumed_step'] == args.stop
        assert origin['sha256'] == result['checkpoint_sha256']
        assert json.loads((out / f'validation_{args.stop:05d}.json').read_text()) == json.loads(
            (next_out / f'validation_{args.stop:05d}.json').read_text())
        first = lines(next_out / 'updates.jsonl')[0]
        assert first['step'] == args.stop + 1
        assert {key: first[key] for key in restore['fields']} == restore['fields']
        result.update(next_update_exact=True, validation142_exact=True,
                      actual_next_step=first['step'])
    else:
        torch.set_num_threads(1)
        train, validation = Windows('train'), Windows('validation')
        rows = [row for stop in range(5000, args.stop + 1, 5000)
                for row in lines(output(stop) / 'updates.jsonl')]
        assert [row['step'] for row in rows] == list(range(1, args.stop + 1))
        specs = [train.spec(index) for index in range(args.stop)]
        samples = [f"episode{s['episode_index']}:frame{s['frame']}" for s in specs]
        assert [row['sample'] for row in rows] == samples
        assert [row['task_index'] for row in rows] == [spec['task_index'] for spec in specs]
        assert [row['episode_index'] for row in rows] == [spec['episode_index'] for spec in specs]
        episodes = {spec['episode_index'] for spec in specs}
        assert len(episodes) == 308
        assert not episodes & {item['episode_index'] for item in validation.episodes}
        lengths = {item['episode_index']: item['length'] for item in train.episodes}
        for row, spec in zip(rows, specs):
            assert (row['video_loss'] is not None) == (spec['frame'] + 8 < lengths[spec['episode_index']])
            assert all(torch.isfinite(torch.tensor(row[key])) for key in
                       ['action_loss', 'alignment_loss', 'auxiliary_loss', 'grad_norm'])
            assert row['video_loss'] is None or torch.isfinite(torch.tensor(row['video_loss']))
            assert row['projection']['enabled'] and row['projection']['extra_rng_draws'] == 0
        selected = torch.load(checkpoint, map_location='cpu', weights_only=False)
        latest = torch.load(out / 'latest.pt', map_location='cpu', weights_only=False)
        assert selected['step'] == latest['step'] == args.stop
        for key in ['parameters', 'optimizer', 'rng', 'coverage', 'sources', 'initialization']:
            assert same_values(selected[key], latest[key]), key
        assert selected['sources'] == source_identity()
        assert selected['initialization']['v35_plan_sha256'] == plan['identity_sha256']
        assert all(torch.isfinite(value).all() for value in selected['parameters'].values())
        assert set(selected['coverage']['windows']) == set(samples)
        assert set(selected['coverage']['episodes']) == episodes
        reference = json.loads((BASE / 'outputs/projected_smoke16_attempt0/warm_theia/seed0/initialization.json').read_text())
        assert all(selected['initialization'][key] == reference[key]
                   for key in ['C0', 'initial_action_and_bridge_sha256'])
        expected = [validation.spec(index) for index in range(142)]
        expected_keys = [f"episode{s['episode_index']}:frame{s['frame']}" for s in expected]
        points = []
        for stop in range(5000, args.stop + 1, 5000):
            for path in sorted(output(stop).glob('validation_*.json')):
                measured = json.loads(path.read_text())
                assert measured['windows'] == 142 and measured['episodes'] == 71
                assert [row['sample'] for row in measured['samples']] == expected_keys
                for key in ['action_loss', 'alignment_loss', 'auxiliary_loss']:
                    values = [row[key] for row in measured['samples']]
                    assert all(torch.isfinite(torch.tensor(value)) for value in values)
                    assert abs(sum(values) / 142 - measured['mean_' + key]) < 1e-12
                points.append(str(path))
        result.update(actual_updates=len(rows), train_episodes=308, validation_episodes=71,
            distinct_windows=len(set(samples)), exact_sampler=True, train_validation_overlap=[],
            selected_equals_restore_tested_latest=True, independent_C0=True,
            invalid_video_future_mask_verified=True, validation_points=points)
    write(destination, result)
    print(json.dumps({key: value for key, value in result.items() if key != 'validation_points'}), flush=True)


if __name__ == '__main__':
    main()
