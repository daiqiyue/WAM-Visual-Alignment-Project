"""Compare the carried body's path with clean placement geometry on archived actions."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
from unittest.mock import patch

from research_week_20261204.background_placement_geometry import replay as geometry
from research_week_20261204.placement_pose_retrieval import expanded
from . import residual_failure_replay as failures


HERE, read, sha, write = failures.HERE, geometry.read, geometry.sha, geometry.write
PLAN = HERE / 'residual_placement_geometry_lock.json'
IDENTITY = HERE.parent / 'motion_direct/clean_motion_weights.json'
RESULT = HERE / 'residual_failures_CPU_7598284/verified.json'


def freeze():
    with patch.object(failures.archived, 'PLAN', failures.PLAN):
        residual = failures.archived.checked()
    previous = read(RESULT)
    assert previous['plan'] == sha(failures.PLAN) and previous['new_policy_rollouts'] == 0
    assert {r['case'] for r in previous['failures']} == set(residual['failed_to_anchor'])
    bank = read(geometry.POSE_LOCK)
    assert bank['plus_training_inputs'] == 0
    assert all(sha(Path(path)) == identity for path, identity in bank['sources'].items())
    task_by_language = read(IDENTITY)['instruction_map']
    files = {Path(__file__), failures.PLAN, RESULT, HERE / 'RESIDUAL_PLACEMENT_GEOMETRY.sbatch',
             HERE / 'residual_placement_geometry_protocol.md', Path(geometry.__file__), geometry.POSE_LOCK,
             Path(expanded.__file__), IDENTITY, Path(geometry.archived.__file__)}
    lookup, references, cases = {}, {}, {}
    for cid, cell in residual['cases'].items():
        router = cell['orders']['0']['router']
        actor = read(Path(router['receipt']))
        observed_task = str(cell['spec']['task_index'])
        clean_task = task_by_language[actor['first']['instruction']]
        assert lookup.setdefault(observed_task, clean_task) == clean_task
        assert sha(Path(router['actions'])) == router['key'][0]
        for field in ('receipt', 'actions', 'initial'):
            files.add(Path(router[field]))
        if observed_task not in references:
            label_path = expanded.original.LIBRARY / f'task_{clean_task}' / 'verified.json'
            files.add(label_path)
            _, events = expanded.expanded_exemplars(clean_task, read(label_path))
            references[observed_task] = geometry.reference(events)
            assert all(r['train_episodes'] >= 5 for r in references[observed_task].values())
        cases[cid] = dict(spec=cell['spec'], orders={'0': {'router': router}})
    pairs = residual['failed_to_anchor']
    assert all(anchor is None or cases[cid]['spec']['task_index'] == cases[anchor]['spec']['task_index']
               for cid, anchor in pairs.items())
    assert set(cases) == set(pairs) | {anchor for anchor in pairs.values() if anchor is not None}
    # The existing runner unions these IDs, so an unmatched case is replayed by itself.
    replay_pairs = {cid: (anchor or cid) for cid, anchor in pairs.items()}
    write(PLAN, dict(sources={str(p): sha(p) for p in sorted(files)},
                     failed_to_anchor=pairs, pairs=replay_pairs, cases=cases, train_geometry=references, clean_index=lookup,
                     scored_rollouts=0, plus_training_inputs=0))
    print('Locked physical trajectories, task-roles', len(cases), sum(map(len, references.values())), flush=True)


def run(shard, output):
    plan = read(PLAN)
    assert plan['scored_rollouts'] == plan['plus_training_inputs'] == 0
    with patch.object(geometry, 'PLAN', PLAN), patch.object(geometry.previous, 'checked', return_value=plan):
        geometry.run(shard, output)


def stage(m):
    if m['terminal']:
        return 'terminal_success'
    if m['reached']:
        return 'goal_reached_then_lost'
    if not m['supported']:
        return 'no_clean_geometry_reference'
    if not m['acquired']:
        return 'no_stable_bilateral_contact'
    if not m['ever_in_xy_when_held']:
        return 'held_object_did_not_enter_xy_region'
    if not m['ever_in_both_when_held']:
        return 'held_object_entered_xy_without_height'
    if m['opening_inside']:
        return 'opened_in_region_without_reaching_goal'
    if not m['openings']:
        return 'entered_region_without_observed_held_opening'
    return 'held_opening_outside_region'


def report(root):
    plan = read(PLAN)
    files = sorted(root.glob('shard_*/rows.jsonl'))
    rows = [json.loads(line) for file in files for line in file.read_text().splitlines()]
    assert len(rows) == len({r['case'] for r in rows}) == len(plan['cases'])
    by_id = {r['case']: r['result'] for r in rows}
    assert set(by_id) == set(plan['cases'])
    groups = defaultdict(Counter)
    pairs = []
    for cid, anchor in plan['failed_to_anchor'].items():
        outcome = by_id[cid]
        assert not outcome['outcome']
        clean = by_id.get(anchor)
        clean_goals = {tuple(m['goal']): m for m in clean['placement']} if clean else {}
        category = plan['cases'][cid]['spec']['category']
        for placement in outcome['placement']:
            if placement['terminal']:
                continue
            paired_goal = clean_goals.get(tuple(placement['goal']))
            if clean is not None:
                assert paired_goal and paired_goal['supported'] == placement['supported']
            labels = ['all', category]
            if clean and clean['outcome']:
                labels.append('exact_clean_success')
            for label in labels:
                groups[label][stage(placement)] += 1
            pairs.append(dict(case=cid, anchor=anchor, stage=stage(placement), ood=placement, clean=paired_goal))
    paired_supported = [p for p in pairs if p['ood']['supported'] and p['clean'] and p['clean']['terminal']]
    paired_counts = {side: {key: sum(p[side][key] for p in paired_supported) for key in
                            ('acquired', 'ever_in_xy_when_held', 'ever_in_both_when_held', 'opening_inside')}
                     for side in ('ood', 'clean')}
    write(root / 'verified.json', dict(plan=sha(PLAN), rows=rows, groups=groups, paired_placements=pairs,
                                       matched_successful_reference_roles=len(paired_supported), paired_counts=paired_counts,
                                       outputs={str(path): sha(path) for path in files}, scored_rollouts=0,
                                       plus_training_inputs=0))
    print('Residual placement geometry', dict(groups['all']), 'exact counterpart states', paired_counts, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run', 'report'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--shard', type=int, choices=range(geometry.SHARDS))
    args = parser.parse_args()
    if args.mode == 'freeze':
        freeze()
    elif args.mode == 'run':
        run(args.shard, args.out)
    else:
        report(args.out)
