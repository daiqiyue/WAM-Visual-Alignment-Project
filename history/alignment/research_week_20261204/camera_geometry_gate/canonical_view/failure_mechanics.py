"""Locate shared camera failures by replaying archived commands without policy calls."""

from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
import sys

from research_week_20261204.clean_appearance_router import official_failure_replay as original
from ..qualify import ALIGN, read, sha, write


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'failure_mechanics_lock.json'
ARMS = ('native', 'retrieval', 'canonical')


def freeze():
    control = HERE / 'control_lock.json'
    results = HERE / 'independent_control.json'
    report, plan = read(results), read(control)
    assert report['lock'] == sha(control) and report['new_scored_rollouts'] == 180
    reset_path = Path(plan['fresh_reset'])
    reset = reset_path.with_name('resets.jsonl')
    assert sha(reset) == read(reset_path)['raw']
    cases = {row['case']: row['case_spec'] for row in map(json.loads, reset.read_text().splitlines())}
    rows = {row['case']: row for row in report['rows']}
    clean = {(case['task_index'], case['init_state_id']): key for key, case in cases.items() if case['category'] == 'Clean'}
    failures = [key for key, row in rows.items()
                if row['category'] == 'Camera Viewpoints' and not (row['native']['success'] or row['retrieval']['success'])]
    assert len(failures) == 8
    anchors = {key: clean[(cases[key]['task_index'], cases[key]['init_state_id'])] for key in failures}
    files = [Path(__file__), HERE / 'FAILURE_REPLAY.sbatch', control, results, reset_path, reset,
             Path(original.__file__), ALIGN / 'expanded_plus/environment.py',
             ALIGN / 'v149_background_contact_replay/replay.py', ALIGN / 'vendor/LIBERO-plus/libero/libero/envs/env_wrapper.py']
    replays = {}
    for key in sorted(set(failures) | set(anchors.values())):
        replays[key] = {}
        for arm in ARMS:
            path = Path(rows[key][arm]['receipt'])
            saved = read(path)
            assert saved['case'] == key and saved['variant'] == arm and saved['execution'] == report['lock']
            pair = {name: path.with_name(name + '.npy') for name in ('actions', 'initial_sim_state')}
            assert all(sha(file) == saved['assets'][name + '.npy'] for name, file in pair.items())
            replays[key][arm] = dict(receipt=str(path), actions=str(pair['actions']), initial=str(pair['initial_sim_state']),
                                     action_hash=saved['assets']['actions.npy'])
            files.extend([path, *pair.values()])
    write(LOCK, dict(sources={str(path): sha(path) for path in files}, matched_clean=anchors,
                     replays={key: dict(case=cases[key], actors=actors) for key, actors in replays.items()},
                     diagnostic_only=True, new_scored_rollouts=0, new_optimizer_updates=0))
    print('Locked eight common failures and', len(set(anchors.values())), 'matched clean anchors', flush=True)


def run():
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    plan = read(LOCK)
    assert all(sha(Path(path)) == digest for path, digest in plan['sources'].items())
    output = HERE / f"failure_CPU_{os.environ['SLURM_JOB_ID']}"
    output.mkdir()
    prepare_simulator_logging(output)
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    sys.path.insert(0, str(VENDOR))
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).resolve().is_relative_to(VENDOR)
    torch.set_num_threads(1)
    results = {}
    executed = 0
    for key, row in plan['replays'].items():
        by_hash, actors = {}, {}
        for arm, paths in row['actors'].items():
            action_hash = paths['action_hash']
            if action_hash not in by_hash:
                by_hash[action_hash] = original.replay(row['case'], paths, env_wrapper.ControlEnv)
                executed += 1
            actors[arm] = by_hash[action_hash]
            assert actors[arm]['outcome'] == read(Path(paths['receipt']))['success']
        results[key] = actors
        write(output / f'{key}.json', actors)
        print('Exact archived physics replay', key, flush=True)
    counts = {arm: Counter() for arm in ARMS}
    for failure, anchor in plan['matched_clean'].items():
        for arm in ARMS:
            bad, clean = results[failure][arm], results[anchor][arm]
            if not clean['outcome']:
                counts[arm]['clean_anchor_also_failed'] += 1
                continue
            lost = [predicate for predicate in bad['predicates'] if not predicate['initially'] and not predicate['at_end']]
            assert lost, (failure, arm)
            counts[arm]['paired_clean_success'] += 1
            counts[arm]['never_attained_all_missing_predicates'] += int(all(r['first_true_step'] is None for r in lost))
            counts[arm]['no_sustained_grasp_of_any_movable'] += int(all(
                subject['sustained_bilateral_closed_step'] is None for subject in bad['subjects'].values()
                if subject['movable']))
    write(output / 'verified.json', dict(lock=sha(LOCK), replayed_distinct_commands=executed,
          matched_clean=plan['matched_clean'], summary=counts, rows=results, new_policy_rollouts=0, new_training_inputs=0))
    print(counts, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run'))
    {'freeze': freeze, 'run': run}[parser.parse_args().mode]()
