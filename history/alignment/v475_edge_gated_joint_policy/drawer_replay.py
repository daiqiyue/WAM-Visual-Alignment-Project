"""Replay archived commands for the sole background regression to check task predicates."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys

from v33.common import digest, sha, write
from v291_refresh_failure_physics import goal_readback, replay

from . import evaluate


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'drawer_replay_plan.json'
read = evaluate.read


def freeze():
    control_file = ROOT / 'control_comparison.json'
    score_file = ROOT / 'verified_background.json'
    control, score = read(control_file), read(score_file)
    assert sha(score_file) == control['sources'][str(score_file)]
    differences = control['scopes']['all']['paired']['task_region_vs_native']
    assert not differences['gains'] and len(differences['losses']) == 1
    case_id, = differences['losses']
    _, protocol = evaluate.direct.RUNNER.reference.checked()
    case, = [row for row in protocol['cases'] if row['case_id'] == case_id]
    task, init = case['task_index'], case['spec']['init_state_id']
    target_key = f'clean_t{task:02d}_i{init:02d}'
    target = read(replay.target_anchor.PLAN)['cases'][target_key]['target']
    baseline = evaluate.direct.previous.baseline
    original = baseline.anchor()[case_id]
    variants = dict(native=original, **{arm: score['rows'][case_id][arm] for arm in evaluate.ARMS})
    folders = {arm: Path(row['metadata']).parent for arm, row in variants.items()}
    records = {}
    for arm, folder in folders.items():
        note = read(folder / 'metadata.json')
        assert bool(variants[arm]['success']) == note['success']
        commands = folder / 'actions.npy'
        records[arm] = replay.artifact(folder, note['success'], note['steps'], sha(commands), case)
    vendor = replay.VENDOR / 'libero/libero'
    name = case['spec']['base_task_name']
    initial = vendor / 'init_files/libero_10' / f'{name}.pruned_init'
    bddl = vendor / 'bddl_files/libero_10' / f'{name}.bddl'
    sources = [Path(__file__), score_file, control_file, baseline.ANCHOR, replay.target_anchor.PLAN, Path(replay.__file__),
               Path(goal_readback.__file__), initial, bddl, Path(case['canonical_start_reference'])]
    for folder in folders.values():
        sources.extend(folder / n for n in ('actions.npy', 'metadata.json', 'initial_sim_state.npy',
                                               'raw_initial_state_guard.json', 'canonical_start_guard.json'))
    plan = dict(case=case, target=target, initial=str(initial), bddl=str(bddl), records=records,
                sources={str(source): sha(source) for source in sources},
                only_saved_commands=True, new_scored_rollouts=0)
    plan['identity_sha256'] = digest(plan)
    assert not PLAN.exists()
    write(PLAN, plan)
    print('DRAWER_PHYSICAL_REPLAY_LOCKED', case_id, target, flush=True)


def run():
    from simulator_logging import prepare_simulator_logging

    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k:v for k,v in plan.items() if k != 'identity_sha256'})
    assert all(sha(path) == h for path,h in plan['sources'].items())
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    os.environ['LIBERO_CONFIG_PATH'] = str(replay.ROOT / 'phase1/configs/libero')
    sys.path.insert(0, str(replay.VENDOR))
    work = ROOT / f"CPU_drawer_{os.environ['SLURM_JOB_ID']}"
    work.mkdir()
    prepare_simulator_logging(work)
    reports = {}
    for arm, record in plan['records'].items():
        destination = work / f'{arm}_trace.json'
        event = replay.simulate(plan, record, destination)
        event.update(trace=str(destination), sha256=sha(destination), original_score=record['score'])
        reports[arm] = dict(events=event, predicates=goal_readback.trace(event, plan['target']))
    assert all(r['events']['original_score'] == r['predicates']['all_at_stop'] for r in reports.values())
    output = ROOT / 'drawer_replay.json'
    assert not output.exists()
    write(output, dict(plan=plan['identity_sha256'], task=plan['case']['case_id'], target=plan['target'],
                       arms=reports, only_saved_commands=True, new_scored_rollouts=0))
    print('DRAWER_PHYSICAL_REPLAY_VERIFIED', {k:r['predicates']['goals'] for k,r in reports.items()}, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'run'))
    {'freeze': freeze, 'run': run}[cli.parse_args().stage]()
