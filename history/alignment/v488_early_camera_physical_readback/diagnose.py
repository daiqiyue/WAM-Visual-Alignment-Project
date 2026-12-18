"""Replay saved commands in every score-discordant early-camera development case."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import sys

from v33.common import digest, sha, write
from v291_refresh_failure_physics import goal_readback, replay
from v486_early_camera_reliability import evaluate


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
ARMS = ('native', *evaluate.ARMS)
read = evaluate.read


def freeze():
    source_files = {name: evaluate.OUT / name / 'direct_plus.json' for name in evaluate.ARMS}
    results = {name: read(path) for name, path in source_files.items()}
    locked = evaluate.checked()
    for report in results.values():
        assert report['plan'] == locked['identity_sha256']
        assert all(sha(path) == value for path, value in report['sources'].items())
    selected = {case for report in results.values() for key in ('gains', 'losses')
                for case in report['metrics']['all'][key]}
    outcomes = {name: {row['case']: row for row in report['rows']} for name, report in results.items()}
    assert all(len(rows) == 120 for rows in outcomes.values())
    assert selected == {case for rows in outcomes.values() for case, row in rows.items()
                        if row['native'] != row['success']}
    _, protocol = evaluate.runner.reference.checked()
    native = evaluate.anchor.anchor()
    targets_file = replay.target_anchor.PLAN
    targets = read(targets_file)['cases']
    files = {Path(__file__), ROOT / 'CPU.sbatch', *source_files.values(), evaluate.PLAN, evaluate.anchor.ANCHOR,
             targets_file, Path(replay.__file__), Path(goal_readback.__file__),
             Path(sys.modules[replay.Trace.__module__].__file__)}
    cases = {}
    for case in protocol['cases']:
        case_id = case['case_id']
        if case_id not in selected:
            continue
        assert case['category'] == 'Sensor Noise'
        spec = case['spec']
        target = targets[f"clean_t{case['task_index']:02d}_i{spec['init_state_id']:02d}"]['target']
        roots = replay.VENDOR / 'libero/libero'
        base_name = spec['base_task_name']
        initial = roots / 'init_files/libero_10' / f'{base_name}.pruned_init'
        bddl = roots / 'bddl_files/libero_10' / f'{base_name}.bddl'
        files.update((initial, bddl, Path(case['canonical_start_reference'])))
        records = {}
        for name, row in [('native', native[case_id]), *[(name, rows[case_id]) for name, rows in outcomes.items()]]:
            folder = Path(row['metadata']).parent
            artifact_files = [folder / filename for filename in ('actions.npy', 'metadata.json', 'initial_sim_state.npy',
                               'raw_initial_state_guard.json', 'canonical_start_guard.json')]
            files.update(artifact_files)
            records[name] = replay.artifact(folder, bool(row['success']), row['steps'], sha(artifact_files[0]), case)
        assert any(records[name]['score'] != records['native']['score'] for name in evaluate.ARMS)
        cases[case_id] = dict(case=case, target=target, initial=str(initial), bddl=str(bddl), records=records)
    assert set(cases) == selected and len(cases) == 8
    plan = dict(cases=cases, selection='All union score discordances, all three archived arms',
                sources={str(path): sha(path) for path in sorted(files)},
                no_policy_sampling=True, new_scored_rollouts=0, training_updates=0)
    plan['identity_sha256'] = digest(plan)
    assert not PLAN.exists()
    write(PLAN, plan)
    print('READBACK_LOCKED', plan['identity_sha256'], sorted(cases), flush=True)


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert all(sha(path) == value for path, value in plan['sources'].items())
    return plan


def run():
    from simulator_logging import prepare_simulator_logging

    plan = checked()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    os.environ['LIBERO_CONFIG_PATH'] = str(replay.ROOT / 'phase1/configs/libero')
    sys.path.insert(0, str(replay.VENDOR))
    output = ROOT / f"CPU_{os.environ['SLURM_JOB_ID']}"
    output.mkdir()
    prepare_simulator_logging(output)
    results = {}
    for case, entry in plan['cases'].items():
        recorded = {}
        for name in ARMS:
            record = entry['records'][name]
            trace = output / f'{case}_{name}.json'
            event = replay.simulate(entry, record, trace)
            event.update(trace=str(trace), sha256=sha(trace), recorded_success=record['score'])
            predicates = goal_readback.trace(event, entry['target'])
            assert event['same_recorded_outcome'] and predicates['all_at_stop'] == record['score']
            recorded[name] = dict(event=event, predicates=predicates)
        results[case] = dict(target=entry['target'], arms=recorded)
        print('READBACK_CASE', case, {name: [val['event'][k] for k in ('first_contact', 'sustained_bilateral',
                              'moved_2cm', 'recorded_success')] for name, val in recorded.items()}, flush=True)
    write(output / 'completed.json', dict(plan=plan['identity_sha256'], rows=results, new_scored_rollouts=0))


def audit(job):
    plan = checked()
    receipt = ROOT / f'CPU_{job}' / 'completed.json'
    result = read(receipt)
    assert result['plan'] == plan['identity_sha256'] and result['new_scored_rollouts'] == 0
    assert set(result['rows']) == set(plan['cases'])
    summary = {name: {'gains': Counter(), 'losses': Counter()} for name in evaluate.ARMS}
    for case, row in result['rows'].items():
        entry = plan['cases'][case]
        assert row['target'] == entry['target'] and set(row['arms']) == set(ARMS)
        events = {}
        for name, arm in row['arms'].items():
            event = arm['event']
            assert event['same_recorded_outcome'] and event['steps'] == entry['records'][name]['steps']
            assert goal_readback.trace(event, entry['target']) == arm['predicates']
            assert event['recorded_success'] == arm['predicates']['all_at_stop'] == entry['records'][name]['score']
            events[name] = event
        for name in evaluate.ARMS:
            intervention, native = events[name], events['native']
            if intervention['recorded_success'] == native['recorded_success']:
                continue
            gain = intervention['recorded_success']
            winner, loser = (intervention, native) if gain else (native, intervention)
            counter = summary[name]['gains' if gain else 'losses']
            counter['pairs'] += 1
            for stage in ('first_contact', 'sustained_bilateral', 'moved_2cm'):
                counter[f'absent_only_in_failure_{stage}'] += winner[stage] is not None and loser[stage] is None
            counter['both_had_stable_contact_and_moved'] += all(
                event['sustained_bilateral'] is not None and event['moved_2cm'] is not None for event in (winner, loser))
    output = ROOT / 'verified.json'
    assert not output.exists()
    write(output, dict(plan=plan['identity_sha256'], receipt=str(receipt), receipt_sha256=sha(receipt),
                       new_scored_rollouts=0, training_updates=0, summary=summary, rows=result['rows']))
    print('READBACK_VERIFIED', summary)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'run', 'audit'))
    parser.add_argument('job', nargs='?')
    args = parser.parse_args()
    {'freeze': freeze, 'run': run, 'audit': lambda: audit(args.job)}[args.stage]()
