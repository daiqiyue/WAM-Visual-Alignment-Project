"""Read all clean and sensor-noise moka-pot cases, including the saved rescue."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import sys

from simulator_logging import prepare_simulator_logging
from v33.common import digest, sha, write
from v486_early_camera_reliability import evaluate as camera
from v487_grasp_transition_refresh import evaluate as refresh
from v488_early_camera_physical_readback import diagnose as mechanics


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
read, replay, goals = mechanics.read, mechanics.replay, mechanics.goal_readback


def freeze():
    locked, protocol = refresh.checked()
    packets = {name: {suite: refresh.ROOT / name / f'verified_{suite}.json' for suite in ('clean', 'plus')}
               for name in refresh.ARMS}
    packets.update({name: {'plus': camera.OUT / name / 'direct_plus.json'} for name in camera.ARMS})
    files = {Path(__file__), ROOT / 'CPU.sbatch', refresh.PLAN, camera.PLAN, refresh.NATIVE, replay.target_anchor.PLAN,
             Path(replay.__file__), Path(goals.__file__), Path(sys.modules[replay.Trace.__module__].__file__)}
    scored = {}
    for arm, paths in packets.items():
        scored[arm] = {}
        for path in paths.values():
            audit = read(path)
            assert audit['plan'] == (locked['identity_sha256'] if arm in refresh.ARMS else camera.checked()['identity_sha256'])
            assert all(sha(p) == value for p, value in audit['sources'].items())
            scored[arm].update({row['case']: row for row in audit['rows']})
            files.add(path)
    archive_files = (mechanics.ROOT/'verified.json', mechanics.ROOT/'verified_shared_stove_task.json')
    known_camera, known_after = [read(path)['rows'] for path in archive_files]
    files.update(archive_files)
    native = refresh.raw_roster()
    targets = read(replay.target_anchor.PLAN)['cases']
    cases = {}
    for case in protocol['cases']:
        cid, spec = case['case_id'], case['spec']
        if case['task_index'] != 2 or case['category'] not in ('Clean', 'Sensor Noise'):
            continue
        rows = {'native': native[cid], **{arm: index[cid] for arm, index in scored.items() if cid in index}}
        target = targets[f"clean_t02_i{spec['init_state_id']:02d}"]['target']
        assert target == 'moka_pot_1'
        vendor = replay.VENDOR / 'libero/libero'
        initial = vendor / 'init_files/libero_10' / f"{spec['base_task_name']}.pruned_init"
        bddl = vendor / 'bddl_files/libero_10' / f"{spec['base_task_name']}.bddl"
        files.update((initial, bddl, Path(case['canonical_start_reference'])))
        entry = dict(case=case, initial=str(initial), bddl=str(bddl), target=target, records={})
        for arm, row in rows.items():
            folder = Path(row['metadata']).parent
            original = [folder / name for name in ('actions.npy', 'metadata.json', 'initial_sim_state.npy',
                                                   'raw_initial_state_guard.json', 'canonical_start_guard.json')]
            files.update(original)
            record = replay.artifact(folder, bool(row['success']), row['steps'], sha(original[0]), case)
            old = known_camera.get(cid, {}).get('arms', {})
            if arm in old:
                record['event'] = old[arm]['event']
            if arm == 'after_grasp' and cid in known_after:
                record['event'] = known_after[cid]['after_grasp']['physical']
            if 'event' in record:
                trace = Path(record['event']['trace'])
                assert sha(trace) == record['event']['sha256']
                files.add(trace)
            entry['records'][arm] = record
        cases[cid] = entry
    assert Counter(entry['case']['category'] for entry in cases.values()) == {'Clean': 2, 'Sensor Noise': 4}
    assert sum(len(entry['records']) for entry in cases.values()) == 26
    plan = dict(scope='Every t02 clean and sensor-noise case in the fixed development roster regardless of outcome',
                sources={str(path): sha(path) for path in sorted(files)}, cases=cases, new_scores=0, optimizer_updates=0)
    plan['identity_sha256'] = digest(plan)
    assert not PLAN.exists()
    write(PLAN, plan)
    print('MOKA_REPLAY_LOCKED', plan['identity_sha256'], sorted(cases), flush=True)


def checked():
    locked = read(PLAN)
    assert digest({k: v for k, v in locked.items() if k != 'identity_sha256'}) == locked['identity_sha256']
    assert all(sha(p) == value for p, value in locked['sources'].items())
    return locked


def run(suite):
    locked = checked()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    os.environ['LIBERO_CONFIG_PATH'] = str(replay.ROOT / 'phase1/configs/libero')
    sys.path.insert(0, str(replay.VENDOR))
    job = os.environ['SLURM_JOB_ID']
    work = ROOT / f'CPU_{job}'
    work.mkdir()
    prepare_simulator_logging(work)
    rows = {}
    for cid, entry in locked['cases'].items():
        if entry['case']['suite'] != suite:
            continue
        rows[cid] = {}
        for arm, record in entry['records'].items():
            if 'event' in record:
                event = record['event']
            else:
                trace = work / f'{cid}_{arm}.json'
                event = replay.simulate(entry, record, trace)
                event.update(trace=str(trace), sha256=sha(trace))
            predicates = goals.trace(event, entry['target'])
            assert event['same_recorded_outcome'] and event['steps'] == record['steps']
            assert predicates['all_at_stop'] == record['score']
            rows[cid][arm] = dict(event=event, predicates=predicates, reused='event' in record)
        print('MOKA_REPLAY_CASE', cid, {arm: d['event']['goal_steps'] for arm, d in rows[cid].items()}, flush=True)
    write(work / 'completed.json', dict(plan=locked['identity_sha256'], rows=rows, suite=suite, new_scores=0))


def audit(jobs):
    from v166_clean_object_motion_readout.probe import slurm_done

    locked = checked()
    rows, receipts = {}, {}
    for suite, job in zip(('clean', 'plus'), jobs, strict=True):
        slurm_done(job)
        path = ROOT / f'CPU_{job}' / 'completed.json'
        final = read(path)
        assert final['plan'] == locked['identity_sha256'] and final['suite'] == suite and final['new_scores'] == 0
        assert set(final['rows']) == {cid for cid, row in locked['cases'].items() if row['case']['suite'] == suite}
        receipts[str(path)] = sha(path)
        rows.update(final['rows'])
    for cid, arms in rows.items():
        entry = locked['cases'][cid]
        assert set(arms) == set(entry['records'])
        for arm, data in arms.items():
            assert goals.trace(data['event'], entry['target']) == data['predicates']
            assert data['predicates']['all_at_stop'] == entry['records'][arm]['score']
    output = ROOT / 'verified.json'
    assert not output.exists()
    write(output, dict(rows=rows, receipts=receipts, plan=locked['identity_sha256'], new_scores=0, optimizer_updates=0))
    print('MOKA_REPLAY_VERIFIED', len(rows), sum(map(len, rows.values())), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'run', 'audit'))
    parser.add_argument('values', nargs='*')
    args = parser.parse_args()
    {'freeze': freeze, 'run': lambda: run(*args.values), 'audit': lambda: audit(args.values)}[args.stage]()
