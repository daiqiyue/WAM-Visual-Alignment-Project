"""Find reciprocal object-choice windows in qualified original clean demonstrations."""

import hashlib
import json
from collections import Counter
from math import dist
from pathlib import Path
import re


BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
ALIGNMENT = ROOT / 'alignment'
SPLIT = ROOT / 'dataset_split_v3.json'
BDDL = ROOT / 'phase1/vendor/LIBERO/libero/libero/bddl_files/libero_10'
COVERAGE = ALIGNMENT / 'v169_clean_object_coverage/verified.json'
BASKET = ALIGNMENT / 'v165_clean_transport_registration'
OUTPUT = BASE / 'clean_handoff_coverage.json'
HORIZON = 8
MOVING = .02
STILL = .01
TRANSPORTED = .08
SEPARATION = 24
CAMERAS = {'image', 'wrist_image'}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def goal_objects():
    tasks = {}
    for path in sorted(BDDL.glob('*.bddl')):
        language, goal = path.read_text().split('(:goal', maxsplit=1)
        instruction, = re.findall(r'\(:language\s+([^\r\n()]+)\)', language)
        objects = tuple(re.findall(r'\((?:In|On)\s+(\S+)\s+[^()]+\)', goal))
        assert len(objects) == len(set(objects))
        if len(objects) == 2:
            tasks[instruction.strip()] = (path, objects)
    assert len(tasks) == 6
    return tasks


def get_choice(frames, frame):
    if frame + HORIZON not in frames:
        return None
    deltas = [dist(a, b) for a, b in zip(frames[frame], frames[frame + HORIZON], strict=True)]
    for moving, still in ((0, 1), (1, 0)):
        if deltas[moving] >= MOVING and deltas[still] <= STILL:
            return moving
    return None


def find_handoff(frames):
    choices = [(frame, choice) for frame in sorted(frames)
               if (choice := get_choice(frames, frame)) is not None]
    for late, next_object in choices:
        previous_object = 1 - next_object
        if late - HORIZON not in frames or dist(frames[late - HORIZON][previous_object],
                                                 frames[late][previous_object]) > STILL:
            continue
        for early, choice in choices:
            if early + SEPARATION > late:
                break
            if (choice == previous_object and
                    dist(frames[early][choice], frames[late][choice]) >= TRANSPORTED):
                return early, late, choice
    return None


def accepted_frames(demo, names):
    frames = {}
    for row in demo['rows']:
        if not row['pose_ok']:
            continue
        views = [row['views'][name] for name in names]
        if all(set(view) == CAMERAS and all(record['accepted'] for record in view.values()) for view in views):
            assert row['frame'] not in frames
            frames[row['frame']] = tuple(row['replay_object_xyz'][name] for name in names)
    return frames


def mine():
    goals = goal_objects()
    split = read(SPLIT)
    rows = {row['episode_index']: row for row in split['episodes']}
    assert len(rows) == len(split['episodes']) == 379
    sources = {str(path): sha(path) for path in (SPLIT, COVERAGE, Path(__file__))}
    basket_plan = BASKET / 'plan.json'
    basket_report = BASKET / 'basket_verified_counts.json'
    basket_bddl = BDDL / (read(basket_plan)['tasks']['basket']['bddl'] + '.bddl')
    basket_completed = BASKET / ('basket_' + read(basket_report)['job']) / 'completed.json'
    basket_instruction, = [name for name, (path, _) in goals.items() if path == basket_bddl]
    sources.update({str(path): sha(path) for path in (basket_plan, basket_report)})
    registration = {task['instruction']: (Path(task['source']), task['sha256'])
                    for task in read(COVERAGE)['tasks'].values() if task['completed']}
    registration[basket_instruction] = (basket_completed, read(basket_report)['source_sha256'])
    coverage, selected = {}, []
    for instruction, (bddl, names) in goals.items():
        source, expected_hash = registration[instruction]
        assert sha(source) == expected_hash
        sources.update({str(source): expected_hash, str(bddl): sha(bddl)})
        receipt = read(source)
        assert receipt['original_clean_only'] and receipt['no_training'] and receipt['novel_policy_rollouts'] == 0
        eligible = {episode: row['split'] for episode, row in rows.items() if row['instruction'] == instruction}
        assert {r['episode']: r['split'] for r in receipt['results'] + receipt['rejected']} == eligible
        totals = {key: Counter(demos=sum(split == key for split in eligible.values()))
                  for key in ('train', 'validation')}
        task_index, = {rows[episode]['task_index'] for episode in eligible}
        for rec in receipt['results']:
            episode, split_name = rec['episode'], rec['split']
            path = source.with_name(f'episode_{episode}.json')
            assert sha(path) == rec['sha256']
            sources[str(path)] = rec['sha256']
            demo = read(path)
            assert demo['episode'] == episode and demo['split'] == split_name
            frames = accepted_frames(demo, names)
            totals[split_name]['registered_demos'] += 1
            totals[split_name]['joint_frames'] += len(frames)
            pair = find_handoff(frames)
            if pair is None:
                continue
            early, late, first = pair
            totals[split_name]['ordered_pairs'] += 1
            totals[split_name][f'earlier_{names[first]}'] += 1
            selected.append(dict(episode=episode, split=split_name, task_index=task_index,
                                 earlier=dict(frame=early, next_object=names[first]),
                                 later=dict(frame=late, next_object=names[1-first]),
                                 source=str(path), source_sha256=rec['sha256']))
        coverage[f't{task_index:02d}'] = dict(instruction=instruction, goals=names, splits=totals)
    assert len({row['episode'] for row in selected}) == len(selected)
    return dict(coverage=coverage, pairs=selected, source_sha256=sources,
                settings=dict(horizon=HORIZON, moving_m=MOVING, still_m=STILL,
                              between_displacement_m=TRANSPORTED, min_frame_gap=SEPARATION),
                interpretation='Earlier transport and a later reciprocal choice, not success-predicate labels',
                only_original_clean=True, policy_updates=0, new_rollouts=0)


if __name__ == '__main__':
    report = mine()
    with OUTPUT.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps(report['coverage'], indent=2))
