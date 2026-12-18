"""Use validated external context for the stationary object during a clean handoff."""

from datetime import datetime, timezone
import json
from pathlib import Path

import mine as strict


OUT = strict.BASE / 'external_context_coverage.json'


def pick(demo, names):
    external = {}
    wrist = {name: set() for name in names}
    for row in demo['rows']:
        if not row['pose_ok']:
            continue
        frame = row['frame']
        if all(row['views'][name]['image']['accepted'] for name in names):
            external[frame] = tuple(row['replay_object_xyz'][name] for name in names)
        for name in names:
            if row['views'][name]['wrist_image']['accepted']:
                wrist[name].add(frame)
    choices = []
    for frame in sorted(external):
        choice = strict.get_choice(external, frame)
        if choice is not None and {frame, frame + strict.HORIZON} <= wrist[names[choice]]:
            choices.append((frame, choice))
    for late, next_object in choices:
        previous = 1 - next_object
        if late - strict.HORIZON not in external or strict.dist(external[late - strict.HORIZON][previous],
                                                               external[late][previous]) > strict.STILL:
            continue
        for early, choice in choices:
            if early + strict.SEPARATION > late:
                break
            if choice == previous and strict.dist(external[early][choice], external[late][choice]) >= strict.TRANSPORTED:
                return early, late, choice
    return None


def mine():
    fixed = strict.read(strict.OUTPUT)
    sources = fixed['source_sha256']
    assert all(strict.sha(Path(path)) == sha for path, sha in sources.items())
    rows = {row['episode_index']: row for row in strict.read(strict.SPLIT)['episodes']}
    requirements = {entry['instruction']: entry['goals'] for entry in fixed['coverage'].values()}
    high_quality = {row['episode'] for row in fixed['pairs']}
    by_task, selected = {}, []
    for path, sha in sources.items():
        if not Path(path).name.startswith('episode_'):
            continue
        demo = strict.read(Path(path))
        episode = demo['episode']
        row = rows[episode]
        split, instruction = row['split'], row['instruction']
        assert demo['split'] == split
        names = requirements[instruction]
        scope = by_task.setdefault(f"t{row['task_index']:02d}", dict(instruction=instruction))
        counts = scope.setdefault(split, dict(qualified_demos=0, pairs=0, strict_pairs=0))
        counts['qualified_demos'] += 1
        pair = pick(demo, names)
        if pair is None:
            assert episode not in high_quality
            continue
        early, late, first = pair
        counts['pairs'] += 1
        counts['strict_pairs'] += episode in high_quality
        selected.append(dict(episode=episode, split=split, task_index=row['task_index'],
                             earlier=dict(frame=early, next_object=names[first]),
                             later=dict(frame=late, next_object=names[1-first]),
                             source=path, source_sha256=sha))
    assert len({row['episode'] for row in selected}) == len(selected)
    return dict(utc=datetime.now(timezone.utc).isoformat(), coverage=by_task, pairs=selected,
                qualification='External local registration for both objects and relevant frames. Wrist local registration for each moving object at both ends of its moving window.',
                fixed_settings=fixed['settings'], strict_source_sha256=strict.sha(strict.OUTPUT),
                execution_sha256=strict.sha(Path(__file__)), only_original_clean=True, policy_updates=0, new_rollouts=0)


if __name__ == '__main__':
    report = mine()
    with OUT.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps(report['coverage'], indent=2))
