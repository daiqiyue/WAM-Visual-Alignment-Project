"""Run the matched clean comparison with independently registered clean terminal poses."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from . import experiment as original


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'expanded_lock.json'
TERMINAL = HERE / 'terminal_CPU_7588782/verified.json'
EARLIER = original.exemplars


def expanded_exemplars(task, split):
    earlier_windows, earlier = EARLIER(task, split)
    bank = defaultdict(list)
    for role, items in earlier.items():
        bank[role].extend(items)
    seen = {(item['episode'], item['frame'], role) for role, items in bank.items() for item in items}
    training = set(split['train_ids'])
    proof = read(TERMINAL)
    assert proof['unique_training_episodes'] == 308 and proof['plus_inputs'] == proof['new_policy_rollouts'] == 0
    for row in proof['rows']:
        if row['task'] != task:
            continue
        episode = row['episode']
        assert episode in training and episode not in split['val_ids']
        for item in row['qualifying']:
            role = tuple(item['goal'])
            assert role[2] in split['names']
            key = episode, item['phase'], role
            if key in seen:
                continue
            seen.add(key)
            bank[role].append(dict(episode=episode, frame=item['phase'], goal=item['goal'],
                                   orientation=item['orientation'], grasp_offset=item['grasp_offset'],
                                   object_relative=item['object_relative'], coverage=item['category']))
    bank = {role: items for role, items in bank.items() if len({item['episode'] for item in items}) >= 5}
    by_slot, windows = defaultdict(list), defaultdict(dict)
    for items in bank.values():
        for item in items:
            by_slot[item['episode'], item['frame']].append(item)
    for (episode, frame), items in by_slot.items():
        known = earlier_windows.get(episode, {}).get(frame)
        if len(items) == 1:
            selected = items[0]
        elif known is not None:
            selected, = [item for item in items if item is known]
        else:
            continue
        windows[episode][frame] = selected
    return windows, bank


def freeze():
    import numpy as np
    import json

    prior = read(original.LOCK)
    terminal = read(TERMINAL)
    assert terminal['lock'] == sha(HERE / 'terminal_lock_v2.json') and terminal['unique_training_episodes'] == 308
    assert all(sha(Path(path)) == digest for path, digest in terminal['sources'].items())
    support = {}
    for task in range(10):
        folder = original.LIBRARY / f'task_{task}'
        split = read(folder / 'verified.json')
        windows, bank = expanded_exemplars(task, split)
        with np.load(folder / 'library.npz', allow_pickle=False) as demos:
            for episode, items in windows.items():
                assert all(demos[f'e{episode}_cmd'][frame, 6] == -1 for frame in items)
        original_actions = original.OLD / f'task_{task}/trials.jsonl'
        baseline = [row for row in map(json.loads, original_actions.read_text().splitlines()) if row['arm'] == 'base']
        support[str(task)] = dict(exemplars=sum(map(len, bank.values())), eligible_roles=len(bank),
                                  original_supported_windows=prior['support'][str(task)]['base_possible_opens'],
                                  baseline_supported_windows=sum(any(frame < row['executed']
                                                             for frame in windows.get(row['source'], [])) for row in baseline),
                                  validation_episodes=len(baseline))
    files = [Path(__file__), HERE / 'expanded_protocol.md', HERE / 'EXPANDED.sbatch', original.LOCK, TERMINAL]
    sources = dict(prior['sources'], **{str(path): sha(path) for path in files})
    write(LOCK, dict(prior, sources=sources, support=support, previous_lock=sha(original.LOCK),
                     expanded_terminal_receipt=sha(TERMINAL)))
    print('locked expanded clean placement coverage', support, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run', 'report'))
    parser.add_argument('output', type=Path, nargs='?')
    parser.add_argument('task', type=int, nargs='?')
    args = parser.parse_args()
    if args.mode == 'freeze':
        freeze()
    else:
        with patch.object(original, 'LOCK', LOCK), patch.object(original, 'exemplars', expanded_exemplars):
            if args.mode == 'run':
                original.run(args.task, args.output)
            else:
                original.report(args.output)
