"""Replay the discordant viewpoint cases from verified archived commands."""

from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
import sys

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.clean_appearance_router import official_failure_replay
from research_week_20261204.placement_pose_retrieval import live as reference

from . import control


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'replay_lock.json'


def freeze():
    report = HERE / 'viewpoint.json'
    evaluated = read(report)
    assert evaluated['lock'] == sha(control.LOCK) and evaluated['plus_training_inputs'] == 0
    old = read(reference.LOCK)
    reset_receipt = Path(old['reset'])
    reset = reset_receipt.with_name('resets.jsonl')
    assert read(reset_receipt)['raw'] == sha(reset)
    cases = {row['case']: row['case_spec'] for row in map(json.loads, reset.read_text().splitlines())}
    paths = [Path(__file__), HERE / 'REPLAY.sbatch', Path(official_failure_replay.__file__), reference.LOCK,
             report, control.LOCK, reset_receipt, reset]
    selected = {}
    for row in evaluated['rows']:
        if row['scene_only'] == row['retrieval']:
            continue
        case = cases[row['case']]
        actors = {}
        for actor, name in [('scene_only', row['candidate']['scene_only']['receipt']), ('retrieval', old['refs'][row['case']]['retrieval'])]:
            receipt = Path(name)
            before = read(receipt)
            assert before['case'] == row['case'] and int(before['success']) == row[actor]
            files = {name: receipt.with_name(name + '.npy') for name in ('actions', 'initial_sim_state')}
            assert all(sha(path) == before['assets'][kind + '.npy'] for kind, path in files.items())
            actors[actor] = dict(receipt=str(receipt), actions=str(files['actions']), initial=str(files['initial_sim_state']))
            paths.extend([receipt, *files.values()])
        selected[row['case']] = dict(case=case, actors=actors)
    assert len(selected) == 10
    write(LOCK, dict(sources={str(path): sha(path) for path in paths}, selected=selected,
                     all_discordant_cases=True, new_policy_rollouts=0, used_for_training=False))


def replay(output, worker):
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    lock = read(LOCK)
    assert all(sha(Path(path)) == expected for path, expected in lock['sources'].items())
    output.mkdir(exist_ok=True, parents=True)
    dest = output / f'worker_{worker}'
    dest.mkdir()
    prepare_simulator_logging(dest)
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    sys.path.insert(0, str(VENDOR))
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).resolve().is_relative_to(VENDOR)
    torch.set_num_threads(1)
    data = {}
    for cid, item in sorted(lock['selected'].items())[worker::5]:
        data[cid] = {actor: official_failure_replay.replay(item['case'], paths, env_wrapper.ControlEnv)
                     for actor, paths in item['actors'].items()}
        assert sum(bool(outcome['outcome']) for outcome in data[cid].values()) == 1
    write(dest / 'verified.json', dict(lock=sha(LOCK), cases=data))


def report(output):
    files = sorted(output.glob('worker_*/verified.json'))
    assert len(files) == 5
    all_cases = {}
    for path in files:
        receipt = read(path)
        assert receipt['lock'] == sha(LOCK) and not set(all_cases) & set(receipt['cases'])
        all_cases.update(receipt['cases'])
    assert set(all_cases) == set(read(LOCK)['selected'])
    summary = {name: Counter() for name in ('retrieval_failed', 'scene_only_failed')}
    for actors in all_cases.values():
        arm, data = next((arm, info) for arm, info in actors.items() if not info['outcome'])
        missing = [r for r in data['predicates'] if not r['at_end']]
        assert missing
        tracked = [p for p in data['subjects'].values() if p['movable']]
        counter = summary[f'{arm}_failed']
        counter['cases'] += 1
        counter['missing_goals_never_attained'] += int(all(r['first_true_step'] is None for r in missing))
        counter['no_sustained_grasp'] += int(all(p['sustained_bilateral_closed_step'] is None for p in tracked))
        counter['moved_no_movable_object_two_cm'] += int(all(p['moves_two_cm_step'] is None for p in tracked))
    write(output / 'verified.json', dict(lock=sha(LOCK), observations=all_cases, failed_actor_observations=summary,
                                        archived_command_replays=2*len(all_cases), new_policy_rollouts=0, plus_training_inputs=0))
    print(summary)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'replay', 'report'))
    parser.add_argument('output', type=Path, nargs='?')
    parser.add_argument('worker', type=int, nargs='?')
    args = parser.parse_args()
    {'freeze': freeze, 'replay': lambda: replay(args.output, args.worker), 'report': lambda: report(args.output)}[args.mode]()
