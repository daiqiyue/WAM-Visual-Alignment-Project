"""Check the shared moka-pot regressions for the separately audited refresh arm."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys

from simulator_logging import prepare_simulator_logging
from v33.common import digest, sha, write
from v487_grasp_transition_refresh import evaluate as refresh

from .diagnose import ROOT, checked, goal_readback, read, replay


PLAN = ROOT / 'closure_plan.json'
REFERENCE = ROOT / 'verified.json'
SOURCE = refresh.ROOT / 'after_grasp/verified_plus.json'


def freeze():
    parent = checked()
    camera, closure = read(REFERENCE), read(SOURCE)
    assert camera['plan'] == parent['identity_sha256']
    assert sha(camera['receipt']) == camera['receipt_sha256']
    refresh_plan, _ = refresh.checked()
    assert closure['plan'] == refresh_plan['identity_sha256']
    assert all(sha(path) == value for path, value in closure['sources'].items())
    raw = {row['case']: row for row in closure['rows']}
    assert len(raw) == 120
    cases = {}
    files = {Path(__file__), PLAN.parent / 'closure_CPU.sbatch', SOURCE, REFERENCE, Path(camera['receipt']),
             *map(Path, parent['sources'])}
    for case, row in camera['rows'].items():
        arms = row['arms']
        assert all(sha(arm['event']['trace']) == arm['event']['sha256'] for arm in arms.values())
        if raw[case]['success'] or not raw[case]['native'] or not arms['native']['event']['recorded_success']:
            continue
        if any(arm['event']['recorded_success'] for name, arm in arms.items() if name != 'native'):
            continue
        entry = dict(parent['cases'][case])
        assert entry['target'] == 'moka_pot_1'
        record = raw[case]
        folder = Path(record['metadata']).parent
        files.update(folder / name for name in ('actions.npy', 'metadata.json', 'initial_sim_state.npy',
                                                'canonical_start_guard.json', 'raw_initial_state_guard.json'))
        files.update(Path(arm['event']['trace']) for arm in arms.values())
        entry['closure_record'] = replay.artifact(folder, False, record['steps'], sha(folder / 'actions.npy'), entry['case'])
        entry['closure_refresh'] = record['scheduled_refresh']
        cases[case] = entry
    assert len(cases) == 3 and set(cases) == set(read(ROOT / 'shared_rollout_regressions.json')['rows'])
    files.add(ROOT / 'shared_rollout_regressions.json')
    plan = dict(cases=cases, sources={str(path): sha(path) for path in sorted(files)},
                training_updates=0, new_scored_rollouts=0)
    plan['identity_sha256'] = digest(plan)
    assert not PLAN.exists()
    write(PLAN, plan)
    print('CLOSURE_REPLAY_LOCKED', plan['identity_sha256'], sorted(cases), flush=True)


def run():
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert all(sha(path) == value for path, value in plan['sources'].items())
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    sys.path.insert(0, str(replay.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(replay.ROOT / 'phase1/configs/libero')
    folder = ROOT / f"CPU_{os.environ['SLURM_JOB_ID']}"
    folder.mkdir()
    prepare_simulator_logging(folder)
    camera_rows = read(REFERENCE)['rows']
    rows = {}
    for case, entry in plan['cases'].items():
        trace = folder / f'{case}.json'
        event = replay.simulate(entry, entry['closure_record'], trace)
        event.update(trace=str(trace), sha256=sha(trace))
        predicates = goal_readback.trace(event, entry['target'])
        assert event['same_recorded_outcome'] and not predicates['all_at_stop']
        camera = {name: dict(physical=row['event'], goals=row['predicates']['goals'])
                  for name, row in camera_rows[case]['arms'].items()}
        rows[case] = dict(closure_refresh=entry['closure_refresh'],
                          after_grasp=dict(physical=event, goals=predicates['goals']), paired=camera)
        print('CLOSURE_REPLAY_CASE', case, event['goal_steps'], [goal['true_at_stop'] for goal in predicates['goals']], flush=True)
    output = ROOT / 'verified_shared_stove_task.json'
    assert not output.exists()
    write(output, dict(plan=plan['identity_sha256'], rows=rows, training_updates=0, new_scored_rollouts=0))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'run'))
    {'freeze': freeze, 'run': run}[cli.parse_args().stage]()
