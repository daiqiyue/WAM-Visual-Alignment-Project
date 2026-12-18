"""Run the two frozen matched actors on the independent 320-case Long panel."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
import csv
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from research_week_20261204.grasp_handoff.archive import publish
from . import confirm_execution as base, confirmation_headless_adapter as adapter
from . import reserve_broad_confirmation as reservation
from .confirm_report import gap_interval, interval


HERE, read, sha, write = base.HERE, base.read, base.sha, base.write
LOCK = HERE / 'broad_closed_loop_lock.json'
RUNS = HERE / 'broad_closed_loop_runs'
RESULTS = HERE / 'broad_closed_loop_results'
ARMS = ('native', 'router')
SHARDS = 8


def assign_shards(cases):
    by_category = sorted({case['category'] for case in cases})
    assert len(by_category) == 8
    shards = [[] for _ in range(SHARDS + 1)]
    next_slot = 0
    for task, category in enumerate(by_category):
        rows = sorted((case for case in cases if case['category'] == category),
                      key=lambda case: (case['task_index'], case['case_id']))
        pilot = next(case for case in rows if case['task_index'] == task)
        shards[0].append(pilot['case_id'])
        for case in rows:
            if case['case_id'] != pilot['case_id']:
                shards[1 + next_slot % SHARDS].append(case['case_id'])
                next_slot += 1
    assert len(shards[0]) == 8 and all(len(shard) == 39 for shard in shards[1:])
    assert len({cid for shard in shards for cid in shard}) == 320
    return shards


def freeze(physical_proof):
    parent = base.checked(base.LOCK)
    sealed_path = reservation.LOCK
    sealed, physical = read(sealed_path), read(physical_proof)
    assert all(sha(Path(path)) == digest for path, digest in sealed['sources'].items())
    assert sealed['checkpoint'] == parent['checkpoint'] and sealed['training_order'] == 0
    assert tuple(sealed['policy_arms']) == ARMS and sealed['planned_scored_rollouts'] == 640
    assert sealed['plus_training_inputs'] == sealed['scored_rollouts'] == sealed['scoring_outcomes_used'] == 0
    assert physical['manifest'] == sha(sealed_path) and physical['passed'] == 320
    assert all(physical[key] == 0 for key in ('policy_actions', 'scored_rollouts', 'plus_training_inputs'))
    cases = sealed['cases']
    checks = physical['checks']
    assert {case['case_id'] for case in cases} == set(checks)
    assert not set(checks) & set(parent['records'])
    assert Counter((case['task_index'], case['category']) for case in cases) == {
        (task, category): 4 for task in range(10) for category in physical['by_category']}
    records = {}
    for case in cases:
        cid = case['case_id']
        start = checks[cid]
        assert start['case'] == cid and start['category'] == case['category'] and start['exact_repetitions'] == 2
        assert start['noise'] == case['expected_noise_code']
        witness = dict(post_warmup_simulator_state_sha256=start['physics'], robot=start['robot'],
                       noise_code=start['noise'], goal_before_policy=False)
        records[cid] = dict(case=dict(case, CPU_warm_physics_sha256=start['physics']), witness=witness)
    sources = (Path(__file__), Path(adapter.__file__), HERE / 'BROAD_CLOSED_LOOP.sbatch',
               HERE / 'BROAD_CLOSED_LOOP_DISPATCH.sbatch', HERE / 'BROAD_CLOSED_LOOP_REPORT.sbatch',
               HERE / 'broad_closed_loop_protocol.md', sealed_path, physical_proof, base.LOCK, *base.shared_sources())
    lock = dict(sources={str(path): sha(path) for path in sources}, records=records, shards=assign_shards(cases),
                conditions=list(ARMS), selection={'method': 'router', 'rule': 'Frozen matched comparison'},
                checkpoint=parent['checkpoint'], seed=parent['seed'], warmup=parent['warmup'],
                step_limit=parent['step_limit'], plus_training_inputs=0, optimizer_updates=0,
                scored_rollouts_before_lock=0, planned_rollouts=640, raw_initial_states=sealed['distinct_raw_initial_states'])
    assert (lock['seed'], lock['warmup'], lock['step_limit']) == (7, 10, 520)
    write(LOCK, lock)
    print('Frozen broad Long comparison', sha(LOCK), 'cases', len(records), flush=True)


@contextmanager
def harness():
    with patch.multiple(base, LOCK=LOCK, RUNS=RUNS, CONTROL_ARMS=ARMS, pre_action=adapter.pre_action):
        yield


def run(slot, physical_proof):
    if not LOCK.is_file():
        assert slot == 0
        freeze(physical_proof)
    with harness():
        base.run(slot)


def summarize(rows):
    diff = lambda r: r['router'] - r['native']
    return dict(n=len(rows), successes={arm: sum(r[arm] for r in rows) for arm in ARMS},
                paired_wins=sum(diff(row) == 1 for row in rows), paired_losses=sum(diff(row) == -1 for row in rows),
                delta_points=100 * sum(map(diff, rows)) / len(rows), task_cluster_interval=interval(rows, diff))


def report():
    lock, identity = base.checked(LOCK), sha(LOCK)
    assert not RESULTS.exists() and lock['planned_rollouts'] == 640
    rows, files = [], {LOCK: identity}
    with harness():
        for cid, cell in sorted(lock['records'].items()):
            case = cell['case']
            arms = base.existing(case, identity, lock['checkpoint']['digest'])
            assert set(arms) == set(ARMS) and arms['native']['choice'] == 'native'
            assert all(r['method'] == arm for arm, r in arms.items())
            assert all(arms['native']['first'][key] == value for key, value in cell['witness'].items())
            if arms['router']['choice'] == 'native':
                base.original.assert_same_trajectory(arms['native'], arms['router'])
            row = dict(case=cid, task=case['task_index'], category=case['category'],
                       known_name=case.get('official_name_in_recorded_sources', False),
                       actor=arms['router']['choice'], raw_state=case['raw_float64_sha256'])
            for arm, entry in arms.items():
                path = Path(entry['receipt'])
                files[path] = sha(path)
                files.update({path.with_name(name): digest for name, digest in entry['assets'].items()})
                row.update({arm: int(entry['success']), f'{arm}_steps': entry['steps'],
                            f'{arm}_seconds': entry['seconds'], f'{arm}_reason': entry['reason'],
                            f'{arm}_receipt': str(path)})
            rows.append(row)
    categories = {key: [r for r in rows if r['category'] == key] for key in sorted({r['category'] for r in rows})}
    assert len(rows) * len(ARMS) == lock['planned_rollouts'] and all(len(v) == 40 for v in categories.values())
    clean = categories['Clean']
    ood = [r for r in rows if r['category'] != 'Clean']
    six = [r for r in ood if r['category'] != 'Language Instructions']
    groups = dict(categories, **{'OOD all seven': ood, 'OOD visual and physical': six,
                                'OOD unknown name': [r for r in ood if not r['known_name']],
                                'OOD previously named': [r for r in ood if r['known_name']]})
    counts = {label: summarize(items) for label, items in groups.items()}
    gaps = {}
    for label in ('OOD all seven', 'OOD visual and physical'):
        gaps[label] = {}
        for arm in ARMS:
            points = 100 * (sum(r[arm] for r in clean) / len(clean) -
                            counts[label]['successes'][arm] / counts[label]['n'])
            gaps[label][arm] = dict(gap_points=points, task_cluster_interval=gap_interval(clean, groups[label], arm))
        gaps[label]['practical_targets'] = dict(ood_gain_at_least_10=counts[label]['delta_points'] >= 10,
                                              gap_at_most_10=gaps[label]['router']['gap_points'] <= 10 + 1e-8,
                                              clean_decline_at_most_5=counts['Clean']['delta_points'] >= -5)
    RESULTS.mkdir()
    table, proof = RESULTS / 'paired.csv', RESULTS / 'verified.json'
    with table.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(proof, dict(lock=identity, checkpoint=lock['checkpoint']['digest'], result=counts, gaps=gaps,
                      paired_cases=len(rows), distinct_raw_initial_states=len({r['raw_state'] for r in rows}),
                      scored_rollouts=lock['planned_rollouts'], plus_training_inputs=0, csv_sha256=sha(table)))
    files.update({path: sha(path) for path in (table, proof)})
    bundle = RESULTS / 'evidence.zip'
    index = {str(path.relative_to(HERE)): value for path, value in sorted(files.items())}
    with ZipFile(bundle, 'x', ZIP_DEFLATED) as archive:
        for path, expected in sorted(files.items()):
            assert sha(path) == expected
            archive.write(path, path.relative_to(HERE))
        archive.writestr('SHA256.json', json.dumps(index, indent=2))
    with ZipFile(bundle) as archive:
        assert all(sha256(archive.read(name)).hexdigest() == digest for name, digest in index.items())
    print({key: counts[key] for key in ('Clean', 'OOD all seven', 'OOD visual and physical')}, flush=True)
    publish(RESULTS, {str(path): sha(path) for path in (bundle, proof, table)},
            'broad_long_paired_confirmation', 'shared_receipt.json', reserved_bytes=512_000_000)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('run', 'report'))
    parser.add_argument('slot', type=int, nargs='?', choices=range(SHARDS + 1))
    parser.add_argument('physical_proof', type=Path, nargs='?')
    args = parser.parse_args()
    if args.mode == 'run':
        run(args.slot, args.physical_proof)
    else:
        report()
