"""CPU verification of a completed segment and its optional cross-job resume."""
from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess

import torch

from v6.checkpoint import source_identity
from v6.data import Windows
from .common import BASE, load_plan, now, sha, write
from .execution import complete_lines, output_path, read_status, segment_rows
from .verify_training import ARMS, same_values


def main():
    parser = ArgumentParser()
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--stop', type=int, choices=[5000, 10000, 15000, 20000], required=True)
    parser.add_argument('--check-continuation', action='store_true')
    args = parser.parse_args()
    assert not args.check_continuation or args.stop < 20000
    suffix = '_continuation' if args.check_continuation else '_completed'
    destination = BASE / 'verification' / f'{args.arm}_{args.stop:05d}{suffix}.json'
    assert not destination.exists(), destination
    plan = load_plan('training_plan.json')
    out = output_path(args.arm, args.stop)
    status = read_status(out / 'status.json')
    assert status['status'] == 'completed' and status['updates_completed'] == args.stop
    job = str(status['job_id'])
    raw = subprocess.check_output(['sacct', '-j', job, '-n', '-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True)
    scheduler = [line.split('|') for line in raw.splitlines() if line.split('|')[0] == job]
    assert len(scheduler) == 1 and scheduler[0][1:3] == ['COMPLETED', '0:0'], scheduler
    assert status['resume_test']['passed']
    assert status['resume_test']['parameter_max_abs_difference'] == 0
    assert status['inference_test']['exact_repeat'] and status['inference_test']['shape'] == [8, 7]
    restore = json.loads((out / 'all_loss_restore.json').read_text())
    assert restore['passed']
    checkpoint = out / f'step_{args.stop:05d}_locked.pt'
    result = dict(utc=now(), status='completed', arm=args.arm, optimizer_updates=args.stop,
        plan_sha256=plan['identity_sha256'], verifier_sha256=sha(Path(__file__)),
        scheduler=dict(job=job, state=scheduler[0][1], exit_code=scheduler[0][2],
                       elapsed_seconds=int(scheduler[0][3])),
        checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint),
        within_job_restore_passed=True, native_inference_exact_repeat=True)
    evidence = [out / 'status.json', out / 'all_loss_restore.json',
                out / f'validation_{args.stop:05d}.json']
    if args.check_continuation:
        continued = output_path(args.arm, args.stop + 5000)
        origin_path = continued / 'resume_origin.json'
        origin = json.loads(origin_path.read_text())
        assert origin['resumed_step'] == args.stop and origin['strict_parameter_optimizer_rng_restore']
        assert origin['sha256'] == result['checkpoint_sha256']
        resumed_validation = continued / f'validation_{args.stop:05d}.json'
        assert json.loads(evidence[-1].read_text()) == json.loads(resumed_validation.read_text())
        rows = segment_rows(args.arm, args.stop + 5000)
        assert rows and rows[0]['step'] == args.stop + 1
        actual = {field: rows[0][field] for field in restore['fields']}
        assert actual == restore['fields'], (actual, restore['fields'])
        result.update(validation142_exact=True, next_update_exact=True,
            next_update_step=rows[0]['step'], next_update_fields=actual,
            continuation_output=str(continued))
        evidence.extend([origin_path, resumed_validation])
    else:
        torch.set_num_threads(1)
        train, validation = Windows('train'), Windows('validation')
        rows = [] if args.arm == 'weighted' else complete_lines(plan['historical_training_logs'][args.arm])
        for stop in range(5000, args.stop + 1, 5000):
            rows.extend(segment_rows(args.arm, stop))
        assert [row['step'] for row in rows] == list(range(1, args.stop + 1))
        specs = [train.spec(index) for index in range(args.stop)]
        samples = [f"episode{spec['episode_index']}:frame{spec['frame']}" for spec in specs]
        assert [row['sample'] for row in rows] == samples
        assert [row['episode_index'] for row in rows] == [spec['episode_index'] for spec in specs]
        used_episodes = {spec['episode_index'] for spec in specs}
        assert len(used_episodes) == 308
        assert not used_episodes & {item['episode_index'] for item in validation.episodes}
        selected = torch.load(checkpoint, map_location='cpu', weights_only=False)
        latest = torch.load(out / 'latest.pt', map_location='cpu', weights_only=False)
        assert selected['step'] == latest['step'] == args.stop
        assert selected['sources'] == source_identity()
        for key in ['parameters', 'optimizer', 'rng', 'coverage', 'initialization', 'sources']:
            assert same_values(selected[key], latest[key]), key
        assert all(torch.isfinite(value).all() for value in selected['parameters'].values())
        assert set(selected['coverage']['episodes']) == used_episodes
        assert set(selected['coverage']['windows']) == set(samples)
        reference = json.loads((BASE / 'all_5000_milestone.json').read_text())['arms']['baseline']['common_initialization']
        assert all(selected['initialization'][key] == value for key, value in reference.items())
        measured = json.loads(evidence[-1].read_text())
        expected_validation = [validation.spec(index) for index in range(142)]
        assert measured['windows'] == 142 and measured['episodes'] == 71
        assert [row['sample'] for row in measured['samples']] == [
            f"episode{spec['episode_index']}:frame{spec['frame']}" for spec in expected_validation]
        result.update(train_episodes=308, distinct_training_windows=len(set(samples)),
            exact_common_sampler=True, train_validation_overlap=[],
            selected_equals_restore_tested_latest=True, independent_common_C0=True,
            trainable_parameters_finite=True,
            validation={key: value for key, value in measured.items() if key != 'samples'})
    result['evidence'] = {str(path): sha(path) for path in evidence}
    write(destination, result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
