"""Resume a preserved checkpoint with unchanged v34 learning arithmetic."""
from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
import sys
from . import train
from .common import BASE, load_plan, sha, write
from .execution import complete_lines, recovery


def main():
    parser = ArgumentParser()
    parser.add_argument('--arm', required=True, choices=train.ARMS)
    parser.add_argument('--stop-at', type=int, required=True, choices=[5000, 10000, 15000, 20000])
    args = parser.parse_args()
    entry = recovery(args.arm)
    assert entry is not None
    plan = load_plan('training_plan.json')
    assert entry['plan_sha256'] == plan['identity_sha256']
    base = Path(entry['base'])
    contract = base / 'recovery_contract.json'
    assert json.loads(contract.read_text()) == entry
    train.BASE, train.ASSETS = base, Path(entry['assets'])
    original_run = train.core.run

    def run(parameters, mode):
        destination = base / 'outputs' / parameters.label / mode / 'seed0'
        assert not destination.exists(), 'Preserve every attempted output directory'
        destination.mkdir(parents=True)
        snapshot = destination / 'recovery_source_snapshot'
        snapshot.mkdir()
        for source in [Path(__file__), BASE / 'execution.py', contract, BASE / 'execution_manifest.json']:
            shutil.copyfile(source, snapshot / source.name)
        expected = {}
        if args.stop_at == entry['stop']:
            assert sha(entry['restore_checkpoint']) == entry['checkpoint_sha256']
            parameters.resume = entry['restore_checkpoint']
            expected = {row['step']: row for row in complete_lines(Path(entry['failed_output']) / 'updates.jsonl')
                        if row['step'] > entry['restore_step']}
        original_update = train.core.update
        checked = []

        def update(*arguments, **keywords):
            row = original_update(*arguments, **keywords)
            if row['step'] in expected:
                previous = expected[row['step']]
                fields = [key for key in ['sample', 'action_loss', 'alignment_loss', 'video_loss',
                    'grad_norm', 'uniform_alignment_loss', 'auxiliary_loss'] if key in previous]
                differences = {key: [previous[key], row.get(key)] for key in fields if previous[key] != row.get(key)}
                record = dict(step=row['step'], passed=not differences, differences=differences)
                with (destination / 'replay_checks.jsonl').open('a') as stream:
                    stream.write(json.dumps(record) + '\n')
                assert not differences, record
                previous_validation = Path(entry['failed_output']) / f"validation_{row['step']:05d}.json"
                current_validation = destination / previous_validation.name
                if previous_validation.exists() and current_validation.exists():
                    assert json.loads(previous_validation.read_text()) == json.loads(current_validation.read_text())
                    write(destination / f"replayed_validation_{row['step']:05d}.json",
                          dict(passed=True, original=str(previous_validation), repeated=str(current_validation)))
                checked.append(row['step'])
                if len(checked) == len(expected):
                    write(destination / 'replay_verified.json', dict(passed=True, steps=checked,
                        exact_sample_all_losses_and_gradient_norm=True, checkpoint_sha256=entry['checkpoint_sha256']))
            return row

        train.core.update = update
        write(destination / 'recovery_origin.json', dict(contract_sha256=sha(contract),
            checkpoint=parameters.resume, failed_job=entry['failed_job'],
            replay_expected_steps=sorted(expected), learning_sources_unchanged=True))
        original_run(parameters, mode)
        assert set(checked) == set(expected)

    train.core.run = run
    sys.argv = [sys.argv[0], '--arm', args.arm, '--phase', 'full', '--stop-at', str(args.stop_at)]
    train.main()


if __name__ == '__main__':
    main()
